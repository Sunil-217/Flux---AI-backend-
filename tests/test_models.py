from types import SimpleNamespace

from test_auth import client  # noqa: F401  (fixture: isolated in-memory database)

from app.services import llm_provider


def test_a_pick_goes_first_and_keeps_the_fallbacks():
    llm_provider.set_preferred("qwen")
    try:
        chat = llm_provider.plan_attempts("chat")
        assert chat[0].model == "qwen/qwen3.8-27b" and len(chat) > 1
        assert len({(a.provider, a.model) for a in chat}) == len(chat)
        assert llm_provider.plan_attempts("router")[0].model != "made-up"
    finally:
        llm_provider.set_preferred("")


def test_an_unknown_pick_means_auto():
    auto = llm_provider.plan_attempts("chat")
    llm_provider.set_preferred("made-up")
    assert llm_provider.plan_attempts("chat") == auto


def test_the_pick_reaches_the_streaming_chat_call(client, fake_collection, monkeypatch):
    """The header has to survive the middleware and the threaded stream, not just plan_attempts."""
    used = []

    def fake_create(**kwargs):
        used.append(kwargs["model"])
        delta = SimpleNamespace(content="hi", reasoning=None)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])])

    monkeypatch.setattr(llm_provider._providers["groq"].client.chat.completions, "create", fake_create)
    client.post("/auth/signup", json={"name": "A", "email": "pick@example.com", "password": "Test-pass-12345", "phone": "9000000000"})
    token = client.post("/auth/verify-otp", json={"email": "pick@example.com", "code": client.otp_box["code"]}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}", "X-Model": "gpt-oss-20b"}
    client.put("/chats", headers=headers, json={"data": [{"id": "c1", "title": "t", "messages": []}]})
    for path in ("/chat", "/agent/task"):
        used.clear()
        r = client.post(path, headers=headers, json={"chat_id": "c1", "question": "hello", "web_search": False})
        assert used, (path, r.status_code, r.text[:300])
        assert used[0] == "openai/gpt-oss-20b", (path, used)
