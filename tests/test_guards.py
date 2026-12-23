"""Regression tests for the access-control and abuse guards."""

import socket

from app.services import auth_service, url_service
from tests.test_auth import client  # noqa: F401  (shared fixture)


def _login(client, email="u@example.com"):
    client.post("/auth/signup", json={"name": "U", "email": email, "password": "password123", "phone": "1"})
    r = client.post("/auth/verify-otp", json={"email": email, "code": client.otp_box["code"]})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_admin_email_needs_otp_when_email_is_configured(client, monkeypatch):
    monkeypatch.setattr(auth_service, "ADMIN_EMAILS", {"boss@example.com"})
    for name in ("SMTP_HOST", "SMTP_USER", "SMTP_PASS"):
        monkeypatch.setattr(auth_service, name, "x")
    r = client.post("/auth/signup", json={"name": "B", "email": "boss@example.com", "password": "password123", "phone": "1"})
    assert "access_token" not in r.json()


def test_password_change_ends_other_sessions(client):
    old = _login(client)
    r = client.post("/auth/change-password", headers=old,
                    json={"current_password": "password123", "new_password": "password456"})
    assert client.get("/auth/me", headers=old).status_code == 401
    new = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get("/auth/me", headers=new).status_code == 200


def test_knowledge_base_folder_cannot_be_claimed_as_a_chat(client):
    h = _login(client)
    for chat_id in ("kb_5", "kb.5"):
        client.put("/chats", headers=h, json={"data": [{"id": chat_id}]})
        assert client.delete(f"/delete/{chat_id}", headers=h).status_code == 404


def test_quiz_rejects_someone_elses_chat(client):
    h = _login(client)
    assert client.post("/quiz", headers=h, json={"chat_id": "not-mine"}).status_code == 404


def test_url_guard_blocks_non_global_addresses(monkeypatch):
    for ip in ("127.0.0.1", "169.254.169.254", "100.100.100.200", "10.0.0.1"):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, ip=ip, **k: [(2, 1, 6, "", (ip, 0))])
        assert not url_service._is_safe_url("http://example.com/")
