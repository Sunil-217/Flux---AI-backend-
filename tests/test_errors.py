from fastapi.testclient import TestClient

import main
from app.core.config import CORS_ORIGINS


def test_an_unexpected_crash_is_readable_and_keeps_cors_headers():
    def boom():
        raise RuntimeError("secret internal detail")

    main.app.add_api_route("/__boom", boom)
    try:
        r = TestClient(main.app).get("/__boom", headers={"Origin": CORS_ORIGINS[0]})
    finally:
        main.app.router.routes.pop()
    assert r.status_code == 500
    assert r.headers["access-control-allow-origin"] == CORS_ORIGINS[0]
    assert "ref " in r.json()["detail"] and "secret" not in r.text
