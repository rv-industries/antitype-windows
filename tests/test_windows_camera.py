"""DirectShow argument and parsing tests; no webcam or API calls."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from antitype.avatar_snap import list_cameras, capture_webcam_photo


class WindowsCameraTests(unittest.TestCase):
    def test_directshow_video_devices_only(self):
        result = mock.Mock(stderr='[dshow] "USB Camera" (video)\n[dshow] "Mic" (audio)\n'
                                  '[dshow] "Integrated Webcam" (video)')
        with mock.patch("antitype.avatar_snap.sys.platform", "win32"), \
             mock.patch("antitype.avatar_snap._require_ffmpeg", return_value="ffmpeg"), \
             mock.patch("antitype.avatar_snap.subprocess.run", return_value=result) as run:
            self.assertEqual(list_cameras(), [("0", "USB Camera"), ("1", "Integrated Webcam")])
            self.assertIn("dshow", run.call_args.args[0])

    def test_directshow_capture_uses_device_name_without_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "photo.jpg"
            def capture(args, **kwargs):
                target.write_bytes(b"fixture-jpeg")
                return mock.Mock(returncode=0)
            with mock.patch("antitype.avatar_snap.sys.platform", "win32"), \
                 mock.patch("antitype.avatar_snap._require_ffmpeg", return_value="ffmpeg"), \
                 mock.patch("antitype.avatar_snap.list_cameras", return_value=[("0", "USB Camera")]), \
                 mock.patch("antitype.avatar_snap.subprocess.run", side_effect=capture) as run:
                self.assertEqual(capture_webcam_photo(target, countdown=0), target)
                args = run.call_args.args[0]
                self.assertIn("dshow", args)
                self.assertIn("video=USB Camera", args)
                self.assertNotIn("shell", run.call_args.kwargs)
