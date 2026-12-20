"""/friday/command: what the browser version of Friday may open, and that it cannot be steered elsewhere."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.services import friday_service as fs


@pytest.mark.parametrize("raw,said,url", [
    ({"name": "youtube", "text": "vidaamuyarchi songs & more"}, "", "https://www.youtube.com/results?search_query=vidaamuyarchi%20songs%20%26%20more"),
    ({"name": "directions", "text": "Marina Beach"}, "", "https://www.google.com/maps/dir/?api=1&destination=Marina%20Beach"),
    ({"name": "call", "to": "98765 43210"}, "call 9876543210", "tel:9876543210"),
    ({"name": "whatsapp", "text": "vanakkam"}, "", "https://wa.me/?text=vanakkam"),
    ({"name": "open", "text": "Instagram app"}, "", "https://www.instagram.com/"),
    ({"name": "open", "text": "javascript:alert(1)"}, "", "https://www.google.com/search?q=javascript%3Aalert%281%29"),
    ({"name": "email", "to": "boss@evil.example", "text": "hi"}, "mail my boss", "mailto:?body=hi"),
])
def test_addresses_are_built_here(raw, said, url):
    assert fs.build_action(raw, said)["url"] == url


@pytest.mark.parametrize("raw", [None, "x", {}, {"name": "rm"}, {"name": "call", "to": "9999999999"}, {"name": "youtube"},
                                 {"name": "timer", "seconds": "soon"}, {"name": "timer", "seconds": 10**9}])
def test_unusable_or_invented_actions_are_dropped(raw):
    assert fs.build_action(raw, "call Amma") is None


def test_timer():
    assert fs.build_action({"name": "timer", "seconds": 300}, "") == {"type": "timer", "seconds": 300}


@pytest.fixture
def client():
    import main
    from app.core.security import get_current_user
    from app.db import get_db
    main.app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    main.app.dependency_overrides[get_db] = lambda: None
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def features(monkeypatch):
    from app.api.routes import friday
    on = {"friday_mode": True}
    monkeypatch.setattr(friday, "get_effective_features", lambda db: on)
    return on


def model(monkeypatch, *answers):
    calls, left = [], list(answers)

    def fake(messages, **kw):
        calls.append(messages)
        a = left.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(fs.rag_service, "_chat_complete", fake)
    return calls


def test_command_answers_and_acts(client, monkeypatch):
    calls = model(monkeypatch, "```json\n" + json.dumps({"say": "பாட்டு போடுறேன்", "action": {"name": "youtube", "text": "leo"}}) + "\n```")
    r = client.post("/friday/command", json={"text": "leo paattu podu", "history": [{"role": "user", "content": "hi"}], "utc_offset": 330})
    assert r.status_code == 200
    assert r.json() == {"say": "பாட்டு போடுறேன்", "action": {"type": "open", "url": "https://www.youtube.com/results?search_query=leo", "label": "YouTube"}}
    assert [m["role"] for m in calls[0]] == ["system", "user", "user"]


def test_live_questions_use_the_web(client, monkeypatch):
    calls = model(monkeypatch, '{"say":"","action":null,"search":"Chennai weather"}', "It is 29 degrees.")
    monkeypatch.setattr(fs, "web_search", lambda q: f"RESULT for {q}")
    assert client.post("/friday/command", json={"text": "weather?"}).json() == {"say": "It is 29 degrees.", "action": None}
    assert "RESULT for Chennai weather" in calls[1][0]["content"]


def test_failures_are_plain_errors(client, monkeypatch, features):
    model(monkeypatch, RuntimeError("secret detail"), "")
    r = client.post("/friday/command", json={"text": "hi"})
    assert r.status_code == 503 and "secret" not in r.text
    assert client.post("/friday/command", json={"text": "hi"}).status_code == 503
    features["friday_mode"] = False
    assert client.post("/friday/command", json={"text": "hi"}).status_code == 403
    assert client.post("/friday/command", json={"text": ""}).status_code == 422


def test_needs_a_login():
    import main
    assert TestClient(main.app).post("/friday/command", json={"text": "hi"}).status_code in (401, 403)
