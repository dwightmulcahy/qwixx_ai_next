from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen

import pytest

from qwixx_ai import distributed


@pytest.mark.parametrize("value", ["https://example.org", "http://localhost:8765/"])
def test_valid_origin(value):
    assert distributed.public_origin(value) == value.rstrip("/")


@pytest.mark.parametrize("value", ["javascript:alert(1)", "https://user@example.org", "https://example.org/path", "https://example.org?x=1", "https://example.org#x", "https://example.org:0", "https://example.org:99999", "https://example.org\n", 'https://example.org"><script>'])
def test_invalid_origin(value):
    with pytest.raises(ValueError):
        distributed.public_origin(value)


def test_public_origin_ignores_request_host(monkeypatch):
    monkeypatch.setattr(distributed, "PUBLIC_ORIGIN", "https://games.example.org")
    with ThreadingHTTPServer(("127.0.0.1", 0), distributed.Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for path in ("/", "/about", "/robots.txt", "/sitemap.xml"):
                request = Request(f"http://127.0.0.1:{server.server_port}{path}", headers={"Host": "attacker.example"})
                with urlopen(request, timeout=5) as response:
                    page = response.read().decode()
                assert "https://games.example.org" in page
                assert "https://qwixx.dwights.dev" not in page
                assert "attacker.example" not in page
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("origin,override,expected", [
    (distributed.DEFAULT_PUBLIC_ORIGIN, None, True),
    ("https://games.example.org", "false", True),
    ("http://localhost:8765", None, False),
    ("http://localhost:8765", "true", True),
])
def test_secure_cookies_follow_effective_origin(monkeypatch, origin, override, expected):
    monkeypatch.delenv("QWIXX_PUBLIC_ORIGIN", raising=False)
    monkeypatch.delenv("QWIXX_COOKIE_SECURE", raising=False)
    monkeypatch.setattr(distributed, "PUBLIC_ORIGIN", origin)
    if override is not None:
        monkeypatch.setenv("QWIXX_COOKIE_SECURE", override)
    assert distributed.secure_cookies() is expected
