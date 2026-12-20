import winreg

import pytest

from friday import autostart


@pytest.fixture
def sandbox(monkeypatch):
    """Point the module at throw-away registry keys so the real 'friday://' and Run entries are never touched."""
    root = r"Software\FridayTest"
    monkeypatch.setattr(autostart, "PROTOCOL_KEY", root + r"\Classes\friday")
    monkeypatch.setattr(autostart, "RUN_KEY", root + r"\Run")
    yield
    def wipe(path):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_ALL_ACCESS) as k:
                while True:
                    try:
                        sub = winreg.EnumKey(k, 0)
                    except OSError:
                        break
                    wipe(path + "\\" + sub)
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
        except OSError:
            pass
    wipe(root)


def test_launch_command_uses_windowless_python_and_background_flag():
    cmd = autostart.launch_command()
    assert cmd.endswith("--background") and "launcher.py" in cmd


def test_protocol_is_registered_and_kept_pointing_at_this_copy(sandbox):
    assert autostart.protocol_command() is None
    autostart.ensure(True)
    assert autostart.protocol_command() == autostart.launch_command()
    autostart.register_protocol('"old" --background')
    autostart.ensure(True)                                  # moved folder: entry is repaired
    assert autostart.protocol_command() == autostart.launch_command()


def test_login_start_can_be_switched_off_again(sandbox):
    autostart.ensure(True)
    assert autostart.login_start_enabled()
    autostart.ensure(False)
    assert not autostart.login_start_enabled()
    assert autostart.set_login_start(False)                 # already off is fine
