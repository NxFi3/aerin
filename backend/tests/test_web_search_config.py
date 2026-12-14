from backend.core.tools.builtin.web.backends import SearxngBackend, select_backends
from backend.core.tools.builtin.web.httpclient import default_timeout


def test_preferred_backend_keeps_the_other_as_fallback(monkeypatch):
    monkeypatch.setenv("AERIN_SEARCH_BACKEND", "ddgs")
    monkeypatch.delenv("EVANA_SEARCH_BACKEND", raising=False)

    assert [backend.name for backend in select_backends()] == ["ddgs", "searxng"]


def test_legacy_backend_setting_remains_supported(monkeypatch):
    monkeypatch.delenv("AERIN_SEARCH_BACKEND", raising=False)
    monkeypatch.setenv("EVANA_SEARCH_BACKEND", "ddgs")

    assert [backend.name for backend in select_backends()] == ["ddgs", "searxng"]


def test_aerin_searxng_url_takes_precedence(monkeypatch):
    monkeypatch.setenv("AERIN_SEARXNG_URL", "http://127.0.0.1:8081")
    monkeypatch.setenv("EVANA_SEARXNG_URL", "http://127.0.0.1:8080")

    assert SearxngBackend().base_url == "http://127.0.0.1:8081"


def test_aerin_timeout_takes_precedence(monkeypatch):
    monkeypatch.setenv("AERIN_WEB_TIMEOUT", "7")
    monkeypatch.setenv("EVANA_WEB_TIMEOUT", "19")

    assert default_timeout() == 7.0
