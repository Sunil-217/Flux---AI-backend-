from friday import safety as s


def test_risky_labels():
    for t in ["Send", "send message", "Delete", "Delete all", "Pay now", "Place order", "Submit",
              "அனுப்பு", "भेजें", "发送", "Enviar correo", "Uninstall"]:
        assert s.risky_label(t), t
    for t in ["Sending options", "Save", "Cancel", "Open", "Payments history", "", "Search"]:
        assert not s.risky_label(t), t


def test_risky_shortcuts():
    assert s.risky_shortcut(["enter"]) and s.risky_shortcut(["Return"])
    assert s.risky_shortcut(["alt", "f4"])
    assert s.risky_shortcut(["win", "r"])
    assert s.risky_shortcut(["ctrl", "shift", "delete"])
    assert s.risky_shortcut(["delete"], "explorer")
    assert not s.risky_shortcut(["delete"], "notepad")
    assert not s.risky_shortcut(["ctrl", "l"]) and not s.risky_shortcut(["tab"])


def test_enter_is_free_in_calculator_and_editors_but_guarded_elsewhere():
    from friday import safety
    assert safety.risky_shortcut(["enter"], "notepad") is False
    assert safety.risky_shortcut(["enter"], "applicationframehost", "Calculator") is False
    assert safety.risky_shortcut(["enter"], "applicationframehost", "Settings") is True
    assert safety.risky_shortcut(["enter"], "msedge", "Gmail") is True
    assert safety.risky_shortcut(["enter"], "windowsterminal", "PowerShell") is True
    assert safety.risky_shortcut(["enter"]) is True                       # unknown app: ask
    assert safety.risky_shortcut(["alt", "f4"], "notepad") is True        # other risky shortcuts unchanged


def test_only_one_instance_may_run():
    from friday import winutil
    name = "Friday.Test." + str(__import__("os").getpid())
    assert winutil.single_instance(name) is True
    assert winutil.single_instance(name) is False      # a second copy is refused


def test_other_friday_processes_are_found_but_never_ourselves():
    from friday import winutil
    csv_text = ('100,"C:\\Py\\python.exe -m friday"\n'
                '200,".venv\\Scripts\\python  -m friday"\n'
                '300,"python.exe -m pytest tests"\n'
                '400,"python.exe D:\\proj\\friday\\friday\\__main__.py"\n'
                'abc,"python -m friday"\n')
    assert winutil.parse_friday_pids(csv_text, own={100}) == [200, 400]
