"""OS-selecting independent emergency-stop listener."""
import sys
if sys.platform == "darwin":
    from .mac_killswitch import QuartzKillSwitch
    KillSwitch = QuartzKillSwitch
elif sys.platform == "win32":
    from .windows_killswitch import WindowsKillSwitch
    KillSwitch = WindowsKillSwitch
    QuartzKillSwitch = WindowsKillSwitch
else:
    class KillSwitch:
        def __init__(self, on_trigger):
            self.active = False
        def start(self, **kwargs):
            return False
        def stop(self):
            pass
    QuartzKillSwitch = KillSwitch
