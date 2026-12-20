"""/friday/*: only the owner of a PC may reach it, and the relay only carries messages."""
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.websockets import WebSocketDisconnect


@pytest.fixture
def env(monkeypatch):
    import main
    from app import db as database
    from app.api.routes import friday
    from app.core.security import create_access_token
    from app.db import Base, get_db
    from app.models import User

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)
    with Session() as s:
        for i in (1, 2):
            s.add(User(id=i, name=f"U{i}", email=f"u{i}@example.com", password_hash="x", is_verified=True))
        s.commit()

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()
    monkeypatch.setattr(database, "SessionLocal", Session)
    monkeypatch.setattr(friday, "relay", friday.Relay())
    main.app.dependency_overrides[get_db] = override
    with TestClient(main.app) as c:
        c.Session, c.relay = Session, friday.relay
        c.jwt = {i: create_access_token(i) for i in (1, 2)}
        c.hdr = {i: {"Authorization": f"Bearer {c.jwt[i]}"} for i in (1, 2)}
        yield c
    main.app.dependency_overrides.clear()


def register(ws, token=None):
    ws.send_json({"type": "register", "name": "Home PC", **({"token": token} if token else {})})
    return ws.receive_json()


def link(c, ws, user=1):
    code = register(ws)["code"]
    r = c.post("/friday/link", json={"code": code}, headers=c.hdr[user])
    assert r.status_code == 200, r.text
    linked = ws.receive_json()
    assert linked["type"] == "linked"
    return linked["device_id"], linked["token"]


def phone_auth(c, ws, device, user=1):
    ws.send_json({"type": "auth", "token": c.jwt[user], "device_id": device})
    return ws.receive_json()


def test_code_links_the_pc_and_messages_pass_both_ways(env):
    with env.websocket_connect("/friday/pc") as pc:
        device, token = link(env, pc)
        assert env.get("/friday/devices", headers=env.hdr[1]).json()["devices"][0]["online"] is True
        with env.websocket_connect("/friday/remote") as phone:
            assert phone_auth(env, phone, device) == {"type": "relay_ready"}
            opened = pc.receive_json()
            assert opened["type"] == "open"
            phone.send_text('{"type":"task","text":"வணக்கம்"}')
            got = pc.receive_json()
            assert got["client"] == opened["client"] and json.loads(got["data"])["text"] == "வணக்கம்"
            pc.send_json({"type": "data", "client": opened["client"], "data": '{"type":"pong"}'})
            assert phone.receive_json() == {"type": "pong"}
        assert pc.receive_json() == {"type": "close", "client": opened["client"]}
    from app.models import FridayDevice
    with env.Session() as s:                                    # the raw token is never stored
        assert s.query(FridayDevice).one().token_hash != token


def test_another_account_cannot_reach_list_or_remove_the_pc(env):
    with env.websocket_connect("/friday/pc") as pc:
        device, _ = link(env, pc)
        with env.websocket_connect("/friday/remote") as phone:
            assert phone_auth(env, phone, device, user=2)["type"] == "relay_error"
            with pytest.raises(WebSocketDisconnect):
                phone.receive_json()
        assert env.get("/friday/devices", headers=env.hdr[2]).json()["devices"] == []
        assert env.delete(f"/friday/devices/{device}", headers=env.hdr[2]).status_code == 404


def test_signing_in_with_another_account_on_the_pc_moves_it(env):
    with env.websocket_connect("/friday/pc") as pc:
        device, _ = link(env, pc)
        with env.websocket_connect("/friday/remote") as phone:
            assert phone_auth(env, phone, device)["type"] == "relay_ready"
            assert pc.receive_json()["type"] == "open"
            pc.send_json({"type": "new_code"})
            code = pc.receive_json()["code"]
            assert env.post("/friday/link", json={"code": code}, headers=env.hdr[2]).json()["device"]["id"] == device
            with pytest.raises(WebSocketDisconnect):
                phone.receive_json()
        assert env.get("/friday/devices", headers=env.hdr[1]).json()["devices"] == []


def test_a_reinstalled_pc_replaces_its_old_entry(env):
    with env.websocket_connect("/friday/pc") as pc:
        old, _ = link(env, pc)
    with env.websocket_connect("/friday/pc") as pc:
        new, _ = link(env, pc)
        ids = [d["id"] for d in env.get("/friday/devices", headers=env.hdr[1]).json()["devices"]]
        assert ids == [new]


@pytest.mark.parametrize("first", ['{"type":"auth"}', '{"type":"auth","token":"junk","device_id":1}', "not json",
                                   '{"type":"task","text":"hi"}'])
def test_phone_without_a_valid_login_is_closed(env, first):
    with env.websocket_connect("/friday/pc") as pc:
        link(env, pc)
        with env.websocket_connect("/friday/remote") as phone:
            phone.send_text(first)
            with pytest.raises(WebSocketDisconnect):
                assert phone.receive_json()["type"] == "relay_error"
                phone.receive_json()


def test_code_works_once_and_expires(env, monkeypatch):
    from app.api.routes import friday
    with env.websocket_connect("/friday/pc") as pc:
        code = register(pc)["code"]
        pretty = f" {code[:4].lower()}-{code[4:].lower()} "
        assert env.post("/friday/link", json={"code": pretty}, headers=env.hdr[1]).status_code == 200
        assert env.post("/friday/link", json={"code": code}, headers=env.hdr[1]).status_code == 400
    monkeypatch.setattr(friday, "CODE_TTL_S", -1)
    with env.websocket_connect("/friday/pc") as pc:
        code = register(pc)["code"]
        assert env.post("/friday/link", json={"code": code}, headers=env.hdr[1]).status_code == 400
    assert env.post("/friday/link", json={"code": code}).status_code == 401


def test_reconnect_with_token_then_removal_cuts_everything(env):
    with env.websocket_connect("/friday/pc") as pc:
        device, token = link(env, pc)
    with env.websocket_connect("/friday/remote") as phone:
        assert phone_auth(env, phone, device) == {"type": "pc_offline"}
    with env.websocket_connect("/friday/pc") as pc:
        assert register(pc, token) == {"type": "ready", "device_id": device}
        with env.websocket_connect("/friday/remote") as phone:
            assert phone_auth(env, phone, device)["type"] == "relay_ready"
            assert pc.receive_json()["type"] == "open"
            assert env.delete(f"/friday/devices/{device}", headers=env.hdr[1]).status_code == 200
            assert pc.receive_json() == {"type": "unlinked"}
            with pytest.raises(WebSocketDisconnect):
                phone.receive_json()
    with env.websocket_connect("/friday/pc") as pc:
        assert register(pc, token) == {"type": "unlinked"}


def test_banned_account_is_refused(env):
    from app.models import User
    with env.websocket_connect("/friday/pc") as pc:
        device, token = link(env, pc)
        with env.Session() as s:
            s.get(User, 1).is_banned = True
            s.commit()
        with env.websocket_connect("/friday/remote") as phone:
            assert phone_auth(env, phone, device)["type"] == "relay_error"
    with env.websocket_connect("/friday/pc") as pc:
        assert register(pc, token) == {"type": "unlinked"}


def test_flooding_or_huge_messages_drop_the_phone(env):
    with env.websocket_connect("/friday/pc") as pc:
        device, _ = link(env, pc)
        with env.websocket_connect("/friday/remote") as phone:
            phone_auth(env, phone, device)
            assert pc.receive_json()["type"] == "open"
            phone.send_text("x" * 9000)
            assert pc.receive_json()["type"] == "close"
        with env.websocket_connect("/friday/remote") as phone:
            phone_auth(env, phone, device)
            assert pc.receive_json()["type"] == "open"
            for _ in range(60):
                phone.send_text('{"type":"ping"}')
            kinds = [pc.receive_json()["type"]]
            while kinds[-1] == "data":
                kinds.append(pc.receive_json()["type"])
            assert kinds[-1] == "close" and len(kinds) <= 42
