"""OS-selecting desktop controller, with no eager native imports on Linux."""
import sys
from .errors import BlockedAppError, DesktopHaltedError

if sys.platform == "darwin":
    from .mac_desktop import MacDesktopController
    DesktopController = MacDesktopController
elif sys.platform == "win32":
    from .windows_desktop import WindowsDesktopController
    DesktopController = WindowsDesktopController
    MacDesktopController = WindowsDesktopController  # legacy source compatibility
else:
    class DesktopController:
        def __init__(self, **kwargs):
            raise RuntimeError("Desktop control supports Windows 10/11 and macOS only.")
        @staticmethod
        def permission_status():
            return {}
    MacDesktopController = DesktopController
