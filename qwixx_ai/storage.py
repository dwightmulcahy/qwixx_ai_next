"""Prepare private SQLite files on the persistent data volume."""
import os
import sqlite3
import stat


def private_database(path):
    name = os.fspath(path)
    if name != ":memory:":
        for suffix in ("", "-wal", "-shm", "-journal"):
            flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            if not suffix:
                flags |= os.O_CREAT
            try:
                fd = os.open(name + suffix, flags, 0o600)
            except FileNotFoundError:
                if suffix:
                    continue
                raise
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Expected a private regular database file")
                if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
                    raise ValueError("Database file must be owned by the service user")
                if hasattr(os, "fchmod") and stat.S_IMODE(info.st_mode) != 0o600:
                    os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
    return sqlite3.connect(name, check_same_thread=False, timeout=20)
