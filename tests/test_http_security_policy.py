"""Regression checks for secure-cookie and error disclosure policies."""
from pathlib import Path

from qwixx_ai import distributed


def test_cookie_secure_flag_does_not_trust_forwarded_proto():
    source = Path(distributed.__file__).read_text()
    assert "self.headers.get('X-Forwarded-Proto','').lower()=='https'" not in source
    assert "os.getenv('QWIXX_COOKIE_SECURE','false').lower()=='true'" in source


def test_internal_get_errors_are_not_returned_to_clients():
    source = Path(distributed.__file__).read_text()
    assert "logging.exception('Unhandled HTTP GET error')" in source
    assert "self.reply({'error':'Internal server error'},500)" in source
    assert "except Exception as e:self.reply({'error':str(e)},500)" not in source


def test_explicit_https_requires_secure_even_with_compose_default(monkeypatch):
    """Cookie policy follows the effective startup origin, not later env changes."""
    monkeypatch.setenv("QWIXX_COOKIE_SECURE", "false")
    monkeypatch.delenv("QWIXX_PUBLIC_ORIGIN", raising=False)

    # The deployment's default public origin is HTTPS, even without an env var.
    monkeypatch.setattr(distributed, "PUBLIC_ORIGIN", distributed.DEFAULT_PUBLIC_ORIGIN)
    assert distributed.secure_cookies()

    # Origin is resolved and validated at startup, not read from requests or
    # a mutable environment variable each time cookies are issued.
    monkeypatch.setattr(distributed, "PUBLIC_ORIGIN", "https://games.example.org")
    assert distributed.secure_cookies()
    monkeypatch.setattr(distributed, "PUBLIC_ORIGIN", "http://localhost:8765")
    assert not distributed.secure_cookies()

    # Operators can still enforce Secure on a deliberately HTTP origin.
    monkeypatch.setenv("QWIXX_COOKIE_SECURE", "TRUE")
    assert distributed.secure_cookies()
