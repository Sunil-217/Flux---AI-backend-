import json

from test_auth import client  # noqa: F401  (fixture: isolated in-memory database)

from app.api.routes import auth as auth_route
from app.services import email_service


def test_an_api_key_sends_the_code_over_https(monkeypatch):
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_open(request, timeout):
        sent.append(request)
        return Reply()

    monkeypatch.setattr(email_service, "BREVO_API_KEY", "xkeysib-test")
    monkeypatch.setattr(email_service, "SMTP_FROM", "Close AI <sender@example.com>")
    monkeypatch.setattr(email_service.urllib.request, "urlopen", fake_open)
    email_service.send_otp_email("to@example.com", "123456")

    body = json.loads(sent[0].data)
    assert sent[0].full_url == "https://api.brevo.com/v3/smtp/email"
    assert body["sender"]["email"] == "sender@example.com" and body["to"] == [{"email": "to@example.com"}]
    assert "123456" in body["textContent"] and "htmlContent" in body


def test_signup_says_so_when_the_code_cannot_be_sent(client, monkeypatch):
    def fail(email, code):
        raise ValueError("We couldn't send the verification code right now.")

    monkeypatch.setattr(auth_route, "send_otp_email", fail)
    r = client.post("/auth/signup", json={"name": "A", "email": "mailfail@example.com", "password": "Test-pass-12345", "phone": "9000000000"})
    assert r.status_code == 503 and "couldn't send" in r.json()["detail"]
