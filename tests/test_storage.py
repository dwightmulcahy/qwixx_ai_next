import os
import stat

import pytest

from qwixx_ai.storage import private_database


def test_database_permissions_and_restart(tmp_path):
    path = tmp_path / "players.sqlite3"
    db = private_database(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE sample(id INTEGER)")
    for item in tmp_path.iterdir():
        assert stat.S_IMODE(item.stat().st_mode) == 0o600
    db.close()
    path.chmod(0o644)
    db = private_database(path)
    assert db.execute("SELECT * FROM sample").fetchall() == []
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    db.close()


@pytest.mark.parametrize("suffix", ["", "-journal", "-shm", "-wal"])
def test_refuse_linked_database_files(tmp_path, suffix):
    target = tmp_path / "other"
    target.write_bytes(b"unchanged")
    path = tmp_path / "players"
    (tmp_path / ("players" + suffix)).symlink_to(target)
    with pytest.raises(OSError):
        private_database(path)
    assert target.read_bytes() == b"unchanged"


def test_refuse_hardlinks(tmp_path):
    path = tmp_path / "players"
    path.touch()
    os.link(path, tmp_path / "other")
    with pytest.raises(ValueError):
        private_database(path)
    private_database(":memory:").close()
    with pytest.raises(FileNotFoundError):
        private_database(tmp_path / "absent" / "db")


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_refuse_foreign_owned_database_before_chmod(tmp_path, monkeypatch, suffix):
    path = tmp_path / "players"
    path.touch(mode=0o600)
    target = tmp_path / ("players" + suffix)
    target.touch()
    target.chmod(0o644)
    real_fstat = os.fstat
    from types import SimpleNamespace

    def foreign_fstat(fd):
        info = real_fstat(fd)
        if info.st_ino == target.stat().st_ino:
            return SimpleNamespace(st_mode=info.st_mode, st_nlink=info.st_nlink,
                                   st_uid=os.geteuid() + 1)
        return info

    monkeypatch.setattr(os, "fstat", foreign_fstat)
    with pytest.raises(ValueError, match="owned by the service user"):
        private_database(path)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
