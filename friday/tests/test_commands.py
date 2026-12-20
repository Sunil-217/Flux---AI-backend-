import pytest
from friday import commands as c


def p(s):
    return c.parse(s)


def test_click_variants():
    assert (p("click 500,300").x, p("click 500,300").y) == (500, 300)
    assert p("click (500, 300)").x == 500
    assert p("click 500 300").y == 300
    d = p("doubleclick 10,20")
    assert d.count == 2 and d.kind == "click"
    assert p("rightclick 10,20").button == "right"
    assert p("click left 500 500 2").count == 2
    assert p("click right").x is None


def test_grid_bounds():
    with pytest.raises(c.CommandError):
        p("click 1200,10")


def test_type_and_press():
    assert p("type hello world").text == "hello world"
    k = p("press ctrl+l")
    assert k.keys == ["ctrl", "l"] and k.count == 1
    assert p("press tab 3").count == 3 and p("press tab 3").keys == ["tab"]
    with pytest.raises(c.CommandError):
        p("type")


def test_scroll_and_drag():
    s = p("scroll 500,500 down 3")
    assert (s.direction, s.count, s.x) == ("down", 3, 500)
    s2 = p("scroll 300")
    assert s2.direction == "down" and s2.count == 3
    d = p("drag 100,100 200,200")
    assert (d.x2, d.y2) == (200, 200)


def test_url_requires_scheme():
    assert p("url https://example.com").text == "https://example.com"
    with pytest.raises(c.CommandError):
        p("url example.com")


def test_confirm_and_done():
    cf = p("confirm 15000 500,500 Send the email?")
    assert cf.ms == 15000 and cf.text == "Send the email?"
    assert p("done All good").text == "All good"
    assert p("confirm 99999999 1,1 x").ms == 30000


def test_noise_and_unsupported():
    assert p("") is None and p("```") is None
    assert p("# comment").kind == "ignored"
    assert p("display 2").kind == "ignored"
    assert p("1. click 5,5").kind == "click"
    assert p("- press enter").kind == "press"
    with pytest.raises(c.CommandError):
        p("explode now")


def test_literal_backslash_n():
    lines = c.split_lines(r"open Notepad\npress enter")
    assert lines == ["open Notepad", "press enter"]


def test_parse_all_reports_errors():
    out = c.parse_all("click 5,5\nbogus\n\ndone ok")
    assert [o[2] is None for o in out] == [True, False, True]


def test_drawing_verbs_parse():
    from friday import commands
    c = commands.parse("rect 100,100 300,250")
    assert (c.kind, c.x, c.y, c.x2, c.y2) == ("rect", 100, 100, 300, 250)
    assert commands.parse("arrow 10,10 500,500").kind == "arrow"
    c = commands.parse("circle 500,500 60")
    assert (c.kind, c.count) == ("circle", 60)
    assert commands.parse("circle 500,500").count == 40
    c = commands.parse("label 200,300 Click here")
    assert (c.kind, c.text) == ("label", "Click here")
    assert commands.parse("clear").kind == "clear"
    assert not commands.parse("rect 1,1 2,2").touches_desktop
    import pytest
    with pytest.raises(commands.CommandError):
        commands.parse("rect 1,1")
    with pytest.raises(commands.CommandError):
        commands.parse("label 5,5")


def test_click_accepts_the_many_ways_models_write_it():
    from friday import commands
    cases = {
        "click 300,655": (300, 655, 1, "left"),
        "click left 300, 655 2": (300, 655, 2, "left"),
        "click left 2, 300, 655": (300, 655, 2, "left"),
        "click double 300 655": (300, 655, 2, "left"),
        "click x2 (300,655)": (300, 655, 2, "left"),
        "click right 120.5, 80": (120.5, 80, 1, "right"),
        "doubleclick 10,20": (10, 20, 2, "left"),
        "click at 500 500": (500, 500, 1, "left"),
    }
    for line, (x, y, n, b) in cases.items():
        c = commands.parse(line)
        assert (c.x, c.y, c.count, c.button) == (x, y, n, b), line
    c = commands.parse("click 3")           # count only: click where the pointer is
    assert c.x is None and c.count == 3
    import pytest
    with pytest.raises(commands.CommandError):
        commands.parse("click banana 1,2")
    with pytest.raises(commands.CommandError):
        commands.parse("click 1 2 3 4")


def test_zoom_command_parses_and_reports_region():
    from friday import commands
    c = commands.parse_all("zoom 100,200 400,500")[0][1]
    assert c.kind == "zoom" and (c.x, c.y, c.x2, c.y2) == (100, 200, 400, 500)
    assert commands.describe(c) == "Zoom in" and not c.touches_desktop
    assert commands.parse_all("zoom 100,200")[0][2]            # needs two points
