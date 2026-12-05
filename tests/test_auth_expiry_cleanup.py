import pytest

from qwixx_ai.player_stats import PlayerStats


def seed(store):
    store.db.executemany("INSERT INTO auth_codes VALUES (?,?,?,?,?,?)", [
        ("expired@example.com", "digest", 100, 0, 0, None),
        ("active@example.com", "digest", 101, 0, 0, None),
    ])
    store.db.executemany("INSERT INTO auth_sessions VALUES (?,?,?)", [
        ("expired", "player", 100), ("active", "player", 101),
    ])
    store.db.commit()


def assert_pruned(store):
    assert store.db.execute("SELECT email FROM auth_codes").fetchall() == [("active@example.com",)]
    assert store.db.execute("SELECT token_hash FROM auth_sessions").fetchall() == [("active",)]


def test_startup_prunes_expired_auth(tmp_path, monkeypatch):
    monkeypatch.setattr("qwixx_ai.player_stats.time.time", lambda: 100)
    path = tmp_path / "players.sqlite3"
    store = PlayerStats(path)
    seed(store)
    store.db.close()
    store = PlayerStats(path)
    try:
        assert_pruned(store)
    finally:
        store.db.close()


def test_request_prunes_even_if_throttled(tmp_path, monkeypatch):
    monkeypatch.setattr("qwixx_ai.player_stats.time.time", lambda: 100)
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASS", "test")
    store = PlayerStats(tmp_path / "players.sqlite3")
    try:
        seed(store)
        store.db.execute("UPDATE auth_codes SET sent=99 WHERE email='active@example.com'")
        store.db.commit()
        with pytest.raises(ValueError, match="60 seconds"):
            store.request_code("active@example.com")
        assert_pruned(store)
    finally:
        store.db.close()


def test_code_rejected_at_exact_expiration(tmp_path, monkeypatch):
    monkeypatch.setattr("qwixx_ai.player_stats.time.time", lambda: 100)
    store = PlayerStats(tmp_path / "players.sqlite3")
    try:
        seed(store)
        with pytest.raises(ValueError, match="expired"):
            store.verify_code("expired@example.com", "123456")
    finally:
        store.db.close()
