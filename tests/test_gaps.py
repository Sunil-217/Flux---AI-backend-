import pytest
from test_auth import client  # noqa: F401  (fixture: isolated in-memory database)

from app.api.routes import public_api
from app.api.routes.media_sources import _is_wanted_file
from app.services import llm_provider, webhook_service


def test_a_readme_without_an_extension_is_indexed():
    assert _is_wanted_file("README", 10) and _is_wanted_file("docs/Readme", 10)
    assert not _is_wanted_file("LICENSE", 10)


def test_webhooks_are_not_delivered_to_private_addresses(monkeypatch):
    assert not webhook_service._is_safe_url("http://127.0.0.1:8000/health")
    assert not webhook_service._is_safe_url("http://169.254.169.254/latest/")


@pytest.mark.parametrize("kind,status", [(llm_provider.ErrorKind.RATE_LIMIT, 429), ("other", 502)])
def test_developer_api_tells_a_rate_limit_apart(kind, status):
    error = RuntimeError("boom")
    error.kind = kind
    assert public_api._upstream_error(error).status_code == status


def test_an_unknown_widget_token_is_reported_as_inactive(client):
    assert client.get("/v1/rag/config", params={"app": "wk_nope"}).json() == {"config": {}, "active": False}
