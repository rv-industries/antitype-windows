"""On-the-fly Windows/macOS webcam capture -> Anam One-Shot Avatar API (POST /v1/avatars)."""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

import requests
import tomlkit

logger = logging.getLogger(__name__)

ANAM_API_BASE = "https://api.anam.ai"
LAST_SNAP_ID_PATH = Path("data/last_snap_avatar_id.txt")
DEFAULT_SNAP_IMAGE_PATH = Path("data/avatar_snap.jpg")
DEFAULT_PRESERVE_IMAGE_PATH = Path("data/avatar_snap_preserve.png")
PRESERVE_IMAGE_SIZE = 1152
PRESERVE_LANDSCAPE_HEIGHT = 768
PRESERVE_MAX_BYTES = 4_500_000
WIDER_PERCENT_MAX = 40


def _require_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg not found on PATH (required for webcam capture). "
            "Install ffmpeg and add its bin directory to PATH (Windows: winget install Gyan.FFmpeg; macOS: brew install ffmpeg)."
        )
    return ffmpeg_bin


def list_cameras() -> list[tuple[str, str]]:
    """List Windows DirectShow or macOS AVFoundation video devices."""
    ffmpeg_bin = _require_ffmpeg()
    backend = "dshow" if sys.platform == "win32" else "avfoundation"
    proc = subprocess.run(
        [ffmpeg_bin, "-f", backend, "-list_devices", "true", "-i", "dummy" if backend == "dshow" else ""],
        capture_output=True,
        text=True,
        check=False,
    )
    cameras: list[tuple[str, str]] = []
    if backend == "dshow":
        for line in proc.stderr.splitlines():
            match = re.search(r'"(.+)"\s+\(video\)', line)
            if match:
                cameras.append((str(len(cameras)), match.group(1)))
        return cameras
    in_video = False
    for line in proc.stderr.splitlines():
        if "AVFoundation video devices:" in line:
            in_video = True
            continue
        if "AVFoundation audio devices:" in line:
            break
        if not in_video:
            continue
        m = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if not m:
            continue
        idx, name = m.group(1), m.group(2).strip()
        if "capture screen" in name.lower():
            continue
        cameras.append((idx, name))
    return cameras


def capture_webcam_photo(
    output_path: Path = DEFAULT_SNAP_IMAGE_PATH,
    *,
    camera: str = "0",
    countdown: int = 3,
) -> Path:
    """Capture an auto-exposure-settled JPEG using the native ffmpeg device."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        "\nFraming tip: sit upright at eye level with chin level (neck clearly visible), "
        "relaxed neutral expression, closed mouth, even front/side lighting (avoid strong "
        "backlight), hands out of frame, head + shoulders centered."
    )
    for sec in range(max(0, countdown), 0, -1):
        print(f"  Capturing in {sec}…", flush=True)
        time.sleep(1.0)
    print("  Hold still — warming up camera white balance (2s)…", flush=True)

    # Capture native Apple CoreVideo bgr0 (matches Photo Booth / OBS color pipeline;
    # avoids ffmpeg's uyvy422 default which lifts blacks to washed-out purple/green).
    # Discard the first 60 warmup frames (~2.0s) so USB webcam auto-white-balance settles.
    input_variants: list[list[str]] = [
        ["-video_size", "1920x1080", "-pixel_format", "bgr0"],
        ["-pixel_format", "bgr0"],
        [],
    ]

    ffmpeg_bin = _require_ffmpeg()
    windows = sys.platform == "win32"
    if windows:
        if camera.isdecimal():
            cameras = dict(list_cameras())
            if camera not in cameras:
                raise ValueError("Camera index not found; run snap-avatar --list-cameras.")
            camera = cameras[camera]
        input_variants = [[], ["-video_size", "1280x720"]]
    last_err = ""
    for extra_args in input_variants:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "dshow" if windows else "avfoundation",
            "-framerate",
            "30",
            *extra_args,
            "-i",
            f"video={camera}" if windows else f"{camera}:none",
            "-vf",
            "select=eq(n\\,60)",
            "-vframes",
            "1",
            "-q:v",
            "2",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            logger.info(
                "Captured webcam photo: %s (%d bytes)",
                output_path,
                output_path.stat().st_size,
            )
            return output_path
        last_err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}"

    raise RuntimeError(
        f"Failed to capture webcam photo from camera {camera!r}: {last_err}. "
        "Check camera index with `antitype snap-avatar --list-cameras` and OS Camera privacy permissions."
    )


def _probe_image_dimensions(image_path: Path) -> tuple[int, int]:
    """Return (width, height) of an image file via ffprobe or ffmpeg."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=s=x:p=0",
                str(image_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        m = re.search(r"(\d+)x(\d+)", proc.stdout.strip())
        if proc.returncode == 0 and m:
            return int(m.group(1)), int(m.group(2))

    ffmpeg_bin = _require_ffmpeg()
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(image_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:\D|$)", proc.stderr)
    if m:
        return int(m.group(1)), int(m.group(2))
    raise RuntimeError(f"Could not determine dimensions for image: {image_path}")


def _strip_png_metadata(png_path: Path) -> None:
    """Remove EXIF/XMP/text/ancillary metadata chunks from a PNG in place."""
    raw = png_path.read_bytes()
    png_sig = b"\x89PNG\r\n\x1a\n"
    if not raw.startswith(png_sig):
        raise RuntimeError(f"Not a valid PNG file: {png_path}")

    keep_chunks = {b"IHDR", b"sRGB", b"iCCP", b"IDAT", b"IEND"}
    out = bytearray(png_sig)
    pos = len(png_sig)
    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        chunk_end = pos + 12 + length
        if chunk_end > len(raw):
            break
        if ctype in keep_chunks:
            out.extend(raw[pos:chunk_end])
        pos = chunk_end
    png_path.write_bytes(bytes(out))


def prepare_preserve_image(
    src_path: Path,
    output_path: Path = DEFAULT_PRESERVE_IMAGE_PATH,
    *,
    trim: int = 0,
) -> Path:
    """Format an image as an exact 1152x1152 8-bit RGB PNG (no EXIF) for Anam imageProcessing='preserve'.

    Widescreen landscape sources (>3:2, e.g. 16:9 webcams) are scaled to fill Anam's exact
    1152x768 centered landscape viewport and horizontally center-cropped before edge-smearing
    the out-of-viewport top/bottom bands (192px each) to 1152x1152. This avoids smeared border
    artifacts leaking into the active 1152x768 stream and maximizes face pixel resolution.
    """
    if not src_path.is_file():
        raise FileNotFoundError(f"Avatar source image not found: {src_path}")
    if trim < 0:
        raise ValueError(f"trim must be >= 0 (got {trim})")

    raw_w, raw_h = _probe_image_dimensions(src_path)
    eff_w = raw_w - 2 * trim
    eff_h = raw_h - 2 * trim
    if eff_w < 64 or eff_h < 64:
        raise ValueError(
            f"trim={trim}px leaves too little image area for {raw_w}x{raw_h} source."
        )

    filters: list[str] = []
    if trim > 0:
        filters.append(f"crop={eff_w}:{eff_h}:{trim}:{trim}")

    landscape_aspect = PRESERVE_IMAGE_SIZE / PRESERVE_LANDSCAPE_HEIGHT
    if (eff_w / eff_h) > landscape_aspect:
        # Cover Anam's centered 1152x768 landscape crop with real pixels (no smeared bands inside frame).
        scale = PRESERVE_LANDSCAPE_HEIGHT / eff_h
        pre_w = max(PRESERVE_IMAGE_SIZE, round(eff_w * scale))
        pre_h = PRESERVE_LANDSCAPE_HEIGHT
        crop_x = (pre_w - PRESERVE_IMAGE_SIZE) // 2
        filters.append(f"scale={pre_w}:{pre_h}:flags=lanczos")
        if pre_w > PRESERVE_IMAGE_SIZE:
            filters.append(f"crop={PRESERVE_IMAGE_SIZE}:{pre_h}:{crop_x}:0")
        scaled_w = PRESERVE_IMAGE_SIZE
        scaled_h = pre_h
    else:
        scale = min(PRESERVE_IMAGE_SIZE / eff_w, PRESERVE_IMAGE_SIZE / eff_h)
        scaled_w = max(2, min(PRESERVE_IMAGE_SIZE, round(eff_w * scale)))
        scaled_h = max(2, min(PRESERVE_IMAGE_SIZE, round(eff_h * scale)))
        filters.append(f"scale={scaled_w}:{scaled_h}:flags=lanczos")

    pad_left = (PRESERVE_IMAGE_SIZE - scaled_w) // 2
    pad_right = PRESERVE_IMAGE_SIZE - scaled_w - pad_left
    pad_top = (PRESERVE_IMAGE_SIZE - scaled_h) // 2
    pad_bottom = PRESERVE_IMAGE_SIZE - scaled_h - pad_top

    if any(p > 0 for p in (pad_left, pad_right, pad_top, pad_bottom)):
        filters.append(
            f"pad={PRESERVE_IMAGE_SIZE}:{PRESERVE_IMAGE_SIZE}:{pad_left}:{pad_top}:black"
        )
        filters.append(
            f"fillborders=left={pad_left}:right={pad_right}:top={pad_top}:bottom={pad_bottom}:mode=smear"
        )
    filters.append("format=rgb24")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _require_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vf",
        ",".join(filters),
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgb24",
        "-map_metadata",
        "-1",
        "-compression_level",
        "9",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
        err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}"
        raise RuntimeError(f"Failed to prepare 1152x1152 preserve PNG: {err}")

    _strip_png_metadata(output_path)

    size_bytes = output_path.stat().st_size
    if size_bytes > PRESERVE_MAX_BYTES:
        raise RuntimeError(
            f"Prepared preserve PNG is {size_bytes:,} bytes, exceeding Anam's {PRESERVE_MAX_BYTES:,}-byte limit."
        )

    logger.info(
        "Prepared preserve PNG: %s (%dx%d -> %dx%d padded to %dx%d, %d bytes)",
        output_path,
        raw_w,
        raw_h,
        scaled_w,
        scaled_h,
        PRESERVE_IMAGE_SIZE,
        PRESERVE_IMAGE_SIZE,
        size_bytes,
    )
    return output_path


def create_anam_avatar(
    image_path: Path,
    *,
    api_key: str,
    display_name: str = "Antitype Clone",
    image_processing: str = "auto",
    wider_percent: int | None = None,
    poll_timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Upload a single photo to Anam POST /v1/avatars and poll until ready."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Avatar source image not found: {image_path}")
    if wider_percent is not None:
        if image_processing == "preserve":
            raise ValueError("wider_percent cannot be combined with imageProcessing='preserve'.")
        if not (0 <= wider_percent <= WIDER_PERCENT_MAX):
            raise ValueError(
                f"wider_percent must be between 0 and {WIDER_PERCENT_MAX} (got {wider_percent})."
            )

    headers = {"Authorization": f"Bearer {api_key}"}
    mime = "image/png" if image_processing == "preserve" else (mimetypes.guess_type(str(image_path))[0] or "image/jpeg")
    form_data: dict[str, str] = {
        "displayName": display_name,
        "imageProcessing": image_processing,
    }
    if wider_percent is not None:
        form_data["widerPercent"] = str(wider_percent)

    logger.info(
        "Uploading %s to Anam One-Shot Avatar API (imageProcessing=%s%s)...",
        image_path,
        image_processing,
        f", widerPercent={wider_percent}" if wider_percent is not None else "",
    )
    with image_path.open("rb") as fh:
        resp = requests.post(
            f"{ANAM_API_BASE}/v1/avatars",
            headers=headers,
            data=form_data,
            files={"imageFile": (image_path.name, fh, mime)},
            timeout=60,
        )

    if not resp.ok:
        raise RuntimeError(
            f"Anam POST /v1/avatars failed (HTTP {resp.status_code}): {resp.text}"
        )

    created = resp.json()
    avatar_id = str(created.get("id", "")).strip()
    if not avatar_id:
        raise RuntimeError(f"Anam POST /v1/avatars returned no id: {created}")

    logger.info("Created Anam avatar %s; polling until ready...", avatar_id)
    deadline = time.perf_counter() + poll_timeout_s
    while time.perf_counter() < deadline:
        check = requests.get(
            f"{ANAM_API_BASE}/v1/avatars/{avatar_id}",
            headers=headers,
            timeout=20,
        )
        if check.ok:
            info = check.json()
            status = str(info.get("status", "")).lower()
            if status in {"failed", "error", "rejected"}:
                raise RuntimeError(f"Anam avatar {avatar_id} failed: {info}")
            if status in {"ready", "active", "completed"} or (
                status not in {"pending", "processing", "creating", "queued"}
                and (
                    info.get("activeVersion")
                    or info.get("landscapeImageUrl")
                    or info.get("imageUrl")
                )
            ):
                logger.info("Anam avatar %s is ready!", avatar_id)
                return info
        time.sleep(2.0)

    logger.warning(
        "Timed out waiting for Anam avatar %s status after %.0fs; returning created ID anyway.",
        avatar_id,
        poll_timeout_s,
    )
    return created


def delete_anam_avatar(
    avatar_id: str, *, api_key: str, hard: bool = False
) -> bool:
    """Delete an ephemeral Anam avatar by ID."""
    url = f"{ANAM_API_BASE}/v1/avatars/{avatar_id}"
    if hard:
        url += "?hard=true"
    try:
        resp = requests.delete(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        if resp.ok:
            logger.info("Cleaned up previous Anam snapshot avatar %s.", avatar_id)
            return True
        logger.warning(
            "Could not delete previous Anam avatar %s (HTTP %s): %s",
            avatar_id,
            resp.status_code,
            resp.text[:200],
        )
    except Exception as exc:
        logger.warning("Could not delete previous Anam avatar %s: %s", avatar_id, exc)
    return False


def save_avatar_id_to_config(
    avatar_id: str, config_path: Path = Path("antitype.toml")
) -> None:
    """Update [avatar].avatar_id in antitype.toml while preserving all comments/formatting."""
    doc = tomlkit.parse(config_path.read_text(encoding="utf-8"))
    if "avatar" not in doc:
        doc["avatar"] = tomlkit.table()
    doc["avatar"]["avatar_id"] = avatar_id
    config_path.write_text(tomlkit.dumps(doc), encoding="utf-8")


def snap_and_register_avatar(
    *,
    api_key: str,
    camera: str = "0",
    countdown: int = 3,
    image_path: Path | None = None,
    display_name: str = "Antitype Clone",
    preserve: bool = False,
    wider_percent: int | None = None,
    trim: int = 0,
    save_to_config: bool = True,
    keep_previous: bool = False,
    config_path: Path = Path("antitype.toml"),
    base_dir: Path | None = None,
) -> str:
    """Capture (or read) a photo, create a one-shot Anam avatar, and optionally save/cleanup."""
    if preserve and wider_percent is not None:
        raise ValueError("Cannot combine preserve=True with wider_percent.")
    root = base_dir if base_dir is not None else config_path.resolve().parent
    snap_img_path = root / DEFAULT_SNAP_IMAGE_PATH
    preserve_img_path = root / DEFAULT_PRESERVE_IMAGE_PATH
    last_id_path = root / LAST_SNAP_ID_PATH
    src_image = (
        image_path.expanduser()
        if image_path is not None
        else capture_webcam_photo(
            snap_img_path, camera=camera, countdown=countdown
        )
    )
    upload_image = src_image
    image_processing = "auto"
    if preserve:
        upload_image = prepare_preserve_image(
            src_image, preserve_img_path, trim=trim
        )
        image_processing = "preserve"
    info = create_anam_avatar(
        upload_image,
        api_key=api_key,
        display_name=display_name,
        image_processing=image_processing,
        wider_percent=wider_percent,
    )
    new_id = str(info["id"])

    prev_id = (
        last_id_path.read_text(encoding="utf-8").strip()
        if last_id_path.is_file()
        else ""
    )
    if not keep_previous and prev_id and prev_id != new_id:
        delete_anam_avatar(prev_id, api_key=api_key, hard=True)

    last_id_path.parent.mkdir(parents=True, exist_ok=True)
    last_id_path.write_text(new_id + "\n", encoding="utf-8")

    if save_to_config and config_path.is_file():
        save_avatar_id_to_config(new_id, config_path=config_path)
        logger.info("Saved avatar_id=%s to %s", new_id, config_path)

    return new_id
