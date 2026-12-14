import stat

import pytest

from qwixx_ai.atomic import atomic_checkpoint


def test_checkpoint_replaces_link_without_following_it(tmp_path):
    target = tmp_path / "other"
    target.write_bytes(b"original")
    path = tmp_path / "latest.pt"
    path.symlink_to(target)
    with atomic_checkpoint(path) as stream:
        stream.write(b"complete")
        assert path.is_symlink()
    assert target.read_bytes() == b"original"
    assert not path.is_symlink()
    assert path.read_bytes() == b"complete"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_failed_checkpoint_preserves_previous_and_removes_temporary(tmp_path):
    path = tmp_path / "trainer.pt"
    path.write_bytes(b"previous")
    with pytest.raises(OSError):
        with atomic_checkpoint(path) as stream:
            stream.write(b"partial")
            raise OSError("interrupted write")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"
