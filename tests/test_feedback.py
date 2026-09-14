"""Per-message feedback: ownership, upsert, clear, and the admin gate."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture
def auth_client(monkeypatch):
    import main
    from app.db import Base, get_db
    from app.api.routes import auth as auth_route

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    main.app.dependency_overrides[get_db] = override_get_db
    box = {}
    monkeypatch.setattr(auth_route, "send_otp_email", lambda email, code: box.update(code=code))
    c = TestClient(main.app)
    c.post("/auth/signup", json={"name": "Kumar", "email": "kumar@example.com", "password": "secret123", "phone": "9999999999"})
    r = c.post("/auth/verify-otp", json={"email": "kumar@example.com", "code": box["code"]})
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    # Own one chat, so per-chat ownership checks have something to find.
    c.put("/chats", json={"data": [{"id": "c1", "title": "t", "messages": [], "createdAt": 1, "updatedAt": 1}]}, headers=headers)
    yield c, headers
    main.app.dependency_overrides.clear()


def test_rating_requires_owning_the_chat(auth_client):
    c, h = auth_client
    r = c.post("/feedback", json={"chat_id": "not-mine", "message_id": "m1", "rating": 1}, headers=h)
    assert r.status_code == 404


def test_rating_is_upserted_per_message(auth_client):
    c, h = auth_client
    assert c.post("/feedback", json={"chat_id": "c1", "message_id": "m1", "rating": 1}, headers=h).json()["rating"] == 1
    r = c.post("/feedback", json={"chat_id": "c1", "message_id": "m1", "rating": -1, "comment": "Too long"}, headers=h)
    assert r.status_code == 200 and r.json()["rating"] == -1

    from app.models import MessageFeedback
    from app.db import get_db
    import main
    db = next(main.app.dependency_overrides[get_db]())
    rows = db.query(MessageFeedback).filter(MessageFeedback.message_id == "m1").all()
    assert len(rows) == 1 and rows[0].rating == -1 and rows[0].comment == "Too long"


def test_rating_must_be_plus_or_minus_one(auth_client):
    c, h = auth_client
    assert c.post("/feedback", json={"chat_id": "c1", "message_id": "m1", "rating": 5}, headers=h).status_code == 400


def test_clearing_a_rating(auth_client):
    c, h = auth_client
    c.post("/feedback", json={"chat_id": "c1", "message_id": "m2", "rating": 1}, headers=h)
    assert c.delete("/feedback/m2", headers=h).status_code == 200

    from app.models import MessageFeedback
    from app.db import get_db
    import main
    db = next(main.app.dependency_overrides[get_db]())
    assert db.query(MessageFeedback).filter(MessageFeedback.message_id == "m2").count() == 0


def test_summary_is_admin_only(auth_client):
    c, h = auth_client
    assert c.get("/admin/feedback", headers=h).status_code == 403


def test_feedback_requires_auth(auth_client):
    c, _ = auth_client
    assert c.post("/feedback", json={"chat_id": "c1", "message_id": "m1", "rating": 1}).status_code in (401, 403)
