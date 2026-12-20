"""Email verification and session regression tests."""
import re
import ssl
from unittest.mock import patch

import pytest

from qwixx_ai.player_stats import PlayerStats


class FakeSMTP:
    messages = []
    connections = []
    logins = []
    starttls_calls = 0

    def __init__(self, host, port, **kwargs):
        self.connections.append((host, port, kwargs.get("timeout")))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def starttls(self, *, context):
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        type(self).starttls_calls += 1

    def login(self, user, password):
        self.logins.append((user, password))

    def send_message(self, message):
        self.messages.append(message)


def _reset_fake_smtp():
    FakeSMTP.messages.clear()
    FakeSMTP.connections.clear()
    FakeSMTP.logins.clear()
    FakeSMTP.starttls_calls = 0


def _configure_shared_smtp(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASS", "test-app-password")


def test_email_registration_signin_and_logout(tmp_path, monkeypatch):
    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    store = PlayerStats(tmp_path / "players.sqlite3")
    with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP):
        assert store.request_code("Player@Example.com", "Player One")["sent"]
        with pytest.raises(ValueError, match="60 seconds"):
            store.request_code("player@example.com")
        code = re.search(r"\b\d{6}\b", FakeSMTP.messages[-1].get_content()).group()
        with pytest.raises(ValueError, match="Incorrect"):
            store.verify_code("player@example.com", "000000" if code != "000000" else "111111")
        verified = store.verify_code("player@example.com", code)
        pid = verified["player"]["id"]
        assert store.authenticate(verified["token"]) == pid
        assert store.authenticate("invalid") is None
        store.logout(verified["token"])
        assert store.authenticate(verified["token"]) is None
        store.db.execute("DELETE FROM auth_codes")
        store.db.commit()
        store.request_code("player@example.com")
        code = re.search(r"\b\d{6}\b", FakeSMTP.messages[-1].get_content()).group()
        assert store.verify_code("player@example.com", code)["player"]["id"] == pid
    store.db.close()


def test_email_requires_smtp_credentials(tmp_path, monkeypatch):
    for key in (
        "QWIXX_SMTP_HOST",
        "QWIXX_SMTP_FROM",
        "QWIXX_SMTP_USER",
        "QWIXX_SMTP_PASSWORD",
        "QWIXX_SMTP_PORT",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USER",
        "SMTP_PASS",
        "GMAIL_ID",
        "GMAIL_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    store = PlayerStats(tmp_path / "players.sqlite3")
    with pytest.raises(RuntimeError, match="not configured"):
        store.request_code("person@example.com")
    store.db.close()


def test_shared_smtp_settings_are_supported(tmp_path, monkeypatch):
    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    store = PlayerStats(tmp_path / "shared.sqlite3")
    with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP):
        assert store.request_code("player@example.com")["sent"]
    assert FakeSMTP.connections == [("smtp.gmail.com", 587, 15)]
    assert FakeSMTP.starttls_calls == 1
    assert FakeSMTP.logins == [("sender@example.com", "test-app-password")]
    assert FakeSMTP.messages[-1]["From"] == "sender@example.com"
    store.db.close()


def test_legacy_smtp_settings_do_not_override_shared_settings(tmp_path, monkeypatch):
    _configure_shared_smtp(monkeypatch)
    monkeypatch.setenv("QWIXX_SMTP_HOST", "wrong.example.com")
    monkeypatch.setenv("QWIXX_SMTP_PORT", "465")
    monkeypatch.setenv("QWIXX_SMTP_USER", "wrong@example.com")
    monkeypatch.setenv("QWIXX_SMTP_PASSWORD", "wrong-password")
    monkeypatch.setenv("QWIXX_SMTP_FROM", "wrong@example.com")
    monkeypatch.setenv("QWIXX_SMTP_SSL", "true")
    monkeypatch.setenv("GMAIL_ID", "wrong@gmail.com")
    monkeypatch.setenv("GMAIL_TOKEN", "wrong-token")
    _reset_fake_smtp()
    store = PlayerStats(tmp_path / "legacy.sqlite3")
    with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP):
        assert store.request_code("player@example.com")["sent"]
    assert FakeSMTP.connections == [("smtp.gmail.com", 587, 15)]
    assert FakeSMTP.starttls_calls == 1
    assert FakeSMTP.logins == [("sender@example.com", "test-app-password")]
    assert FakeSMTP.messages[-1]["From"] == "sender@example.com"
    store.db.close()


def test_smtp_certificate_failure_prevents_credentials_and_code(tmp_path, monkeypatch):
    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    store = PlayerStats(tmp_path / "tls.sqlite3")
    try:
        with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP), patch.object(
            FakeSMTP, "starttls", side_effect=ssl.SSLCertVerificationError("untrusted certificate")
        ):
            with pytest.raises(ssl.SSLCertVerificationError):
                store.request_code("player@example.com")
        assert not FakeSMTP.logins
        assert not FakeSMTP.messages
        assert store.db.execute("SELECT COUNT(*) FROM auth_codes").fetchone()[0] == 0
    finally:
        store.db.close()


def test_verification_digest_is_keyed_and_bound_to_email(tmp_path, monkeypatch):
    import hashlib
    import hmac

    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    store = PlayerStats(tmp_path / "keyed.sqlite3")
    try:
        with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP), patch(
            "qwixx_ai.player_stats.secrets.randbelow", return_value=123456
        ):
            store.request_code("player@example.com")
        digest = store.db.execute("SELECT digest FROM auth_codes").fetchone()[0]
        message = b"player@example.com:123456"
        assert digest == "hmac-v1:" + hmac.new(
            store._verification_key, message, hashlib.sha256
        ).hexdigest()
        assert digest != hashlib.sha256(message).hexdigest()
        assert digest != store._verification_digest("other@example.com", "123456")
        assert store.verify_code("player@example.com", "123456")["token"]
        with pytest.raises(ValueError, match="expired"):
            store.verify_code("player@example.com", "123456")
    finally:
        store.db.close()


def test_restart_and_legacy_digest_cannot_authenticate(tmp_path, monkeypatch):
    import hashlib
    import time

    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    path = tmp_path / "restart.sqlite3"
    store = PlayerStats(path)
    with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP), patch(
        "qwixx_ai.player_stats.secrets.randbelow", return_value=123456
    ):
        store.request_code("player@example.com")
    now = time.time()
    store.db.execute("INSERT INTO auth_codes VALUES (?,?,?,?,?,?)", (
        "legacy@example.com",
        hashlib.sha256(b"legacy@example.com:123456").hexdigest(),
        now + 600, 0, now, None,
    ))
    store.db.commit()
    store.db.close()
    reopened = PlayerStats(path)
    try:
        for email in ("player@example.com", "legacy@example.com"):
            with pytest.raises(ValueError, match="Incorrect"):
                reopened.verify_code(email, "123456")
        assert reopened.db.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    finally:
        reopened.db.close()


def test_session_digest_expiry_and_independent_revocation(tmp_path, monkeypatch):
    import hashlib

    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    clock = [1000000.0]
    monkeypatch.setattr("qwixx_ai.player_stats.time.time", lambda: clock[0])
    store = PlayerStats(tmp_path / "players.sqlite3")
    try:
        with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP):
            def sign_in():
                store.request_code("player@example.com")
                code = re.search(r"\b\d{6}\b", FakeSMTP.messages[-1].get_content()).group()
                return store.verify_code("player@example.com", code)

            first = sign_in()
            clock[0] += 61
            second = sign_in()
        pid = first["player"]["id"]
        assert second["player"]["id"] == pid
        assert first["token"] != second["token"]
        rows = store.db.execute("SELECT token_hash, expires FROM auth_sessions").fetchall()
        assert dict(rows) == {
            hashlib.sha256(first["token"].encode()).hexdigest(): 1000000.0 + 30 * 86400,
            hashlib.sha256(second["token"].encode()).hexdigest(): 1000061.0 + 30 * 86400,
        }
        assert store.authenticate(first["token"]) == pid
        store.logout(first["token"])
        assert store.authenticate(first["token"]) is None
        assert store.authenticate(second["token"]) == pid
        clock[0] = 1000061.0 + 30 * 86400 - 1
        assert store.authenticate(second["token"]) == pid
        clock[0] += 1
        assert store.authenticate(second["token"]) is None
    finally:
        store.db.close()


@pytest.mark.parametrize("boundary", ["expiry", "attempts"])
def test_verification_code_rejects_exact_security_boundary(tmp_path, monkeypatch, boundary):
    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    clock = [1000000.0]
    monkeypatch.setattr("qwixx_ai.player_stats.time.time", lambda: clock[0])
    store = PlayerStats(tmp_path / "boundaries.sqlite3")
    try:
        with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP), patch(
            "qwixx_ai.player_stats.secrets.randbelow", side_effect=[123456, 654321]
        ):
            store.request_code("player@example.com")
            if boundary == "expiry":
                clock[0] += 600
            else:
                for _ in range(5):
                    with pytest.raises(ValueError, match="Incorrect"):
                        store.verify_code("player@example.com", "000000")
                assert store.db.execute("SELECT attempts FROM auth_codes").fetchone()[0] == 5
                clock[0] += 60
            with pytest.raises(ValueError, match="expired or too many attempts"):
                store.verify_code("player@example.com", "123456")
            assert store.db.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
            store.request_code("player@example.com")
            with pytest.raises(ValueError, match="Incorrect"):
                store.verify_code("player@example.com", "123456")
            assert store.verify_code("player@example.com", "654321")["token"]
    finally:
        store.db.close()


def test_session_survives_restart_and_expired_rows_are_pruned(tmp_path, monkeypatch):
    _configure_shared_smtp(monkeypatch)
    _reset_fake_smtp()
    clock = [1000000.0]
    monkeypatch.setattr("qwixx_ai.player_stats.time.time", lambda: clock[0])
    path = tmp_path / "session-restart.sqlite3"
    store = PlayerStats(path)
    try:
        with patch("qwixx_ai.player_stats.smtplib.SMTP", FakeSMTP), patch(
            "qwixx_ai.player_stats.secrets.randbelow", return_value=123456
        ):
            store.request_code("player@example.com")
            session = store.verify_code("player@example.com", "123456")
    finally:
        store.db.close()
    reopened = PlayerStats(path)
    try:
        assert reopened.authenticate(session["token"]) == session["player"]["id"]
    finally:
        reopened.db.close()
    clock[0] += 30 * 86400
    expired = PlayerStats(path)
    try:
        assert expired.authenticate(session["token"]) is None
        assert expired.db.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    finally:
        expired.db.close()


def test_rotation_only_revokes_presented_session_after_success(tmp_path):
    store = PlayerStats(tmp_path / "players.sqlite3")
    email = "rotate@example.com"

    def issue():
        store.db.execute("INSERT INTO auth_codes VALUES (?,?,?,?,?,?)",
                         (email, store._verification_digest(email, "123456"), 1e11, 0, 0, None))
        store.db.commit()

    try:
        issue()
        first = store.verify_code(email, "123456")
        issue()
        other = store.verify_code(email, "123456")
        issue()
        with pytest.raises(ValueError, match="Incorrect"):
            store.verify_code(email, "123457", previous_token=first["token"])
        assert store.authenticate(first["token"]) == first["player"]["id"]
        new = store.verify_code(email, "123456", previous_token=first["token"])
        assert store.authenticate(first["token"]) is None
        assert store.authenticate(other["token"]) == store.authenticate(new["token"]) == first["player"]["id"]
        assert other["token"] != new["token"]
    finally:
        store.db.close()


@pytest.mark.parametrize("email", [
    "first@example.com,second@example.com",
    "first@example.com;second@example.com",
    "first@@example.com",
    "first\x00@example.com",
    "first\x7f@example.com",
    "<first@example.com>",
])
def test_verification_rejects_non_single_mailbox(tmp_path, monkeypatch, email):
    _configure_shared_smtp(monkeypatch)
    store = PlayerStats(tmp_path / "invalid-email.sqlite3")
    try:
        with patch("qwixx_ai.player_stats.smtplib.SMTP") as smtp:
            with pytest.raises(ValueError, match="Invalid email"):
                store.request_code(email)
            smtp.assert_not_called()
        assert store.db.execute("SELECT COUNT(*) FROM auth_codes").fetchone()[0] == 0
    finally:
        store.db.close()


def test_verification_rejects_non_ascii_digits_without_consuming_attempt(tmp_path):
    store = PlayerStats(tmp_path / "invalid-code.sqlite3")
    try:
        email = "player@example.com"
        store.db.execute("INSERT INTO auth_codes VALUES (?,?,?,?,?,?)",
                         (email, store._verification_digest(email, "123456"), 1e11, 0, 0, None))
        store.db.commit()
        with pytest.raises(ValueError, match="Invalid verification code"):
            store.verify_code(email, "１２３４５６")
        assert store.db.execute("SELECT attempts FROM auth_codes").fetchone()[0] == 0
        assert store.verify_code(email, "123456")["token"]
    finally:
        store.db.close()
