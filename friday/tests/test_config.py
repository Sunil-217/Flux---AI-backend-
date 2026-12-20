from friday import config


def test_settings_roundtrip_and_clamp(tmp_path):
    p = tmp_path / "s.json"
    s = config.Settings(settle=99, silence_ms=5, media_resolution="weird", log_level="x")
    s.save(p)
    r = config.Settings.load(p)
    assert r.settle == 5.0 and r.silence_ms == 100 and r.media_resolution == "MEDIUM" and r.log_level == "metrics"


def test_bad_json_gives_defaults(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{nope")
    assert config.Settings.load(p).model == config.Settings().model


def test_env_key_wins(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "abc")
    assert config.get_api_key() == ("abc", "environment")
