import zipfile

import pytest
import torch

from qwixx_ai import checkpoint_io as io


@pytest.mark.parametrize("value", [torch.zeros(1, 1, 1, 1, 1), torch.zeros(65537),
                                   [torch.zeros(1)] * 257, [0] * 4097, float('inf')])
def test_reject_excessive_payload(tmp_path, value):
    path = tmp_path / "state.pt"
    torch.save({"state": value}, path)
    with pytest.raises(ValueError):
        io.read_checkpoint(path)


def test_file_and_archive_limits_precede_loading(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('reached torch'))
    path.write_bytes(b"truncated")
    with pytest.raises(zipfile.BadZipFile):
        io.read_checkpoint(path)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        io.read_checkpoint(link)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.pkl", b"abc")
    with pytest.raises(ValueError, match="Unsupported"):
        io.read_checkpoint(path)
    with zipfile.ZipFile(path, "w") as z:
        for i in range(513):
            z.writestr(str(i), b"")
    with pytest.raises(ValueError, match="exceeds"):
        io.read_checkpoint(path)
    monkeypatch.setattr(io, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="file size"):
        io.read_checkpoint(path)


def test_correction_size_checked_before_allocation(tmp_path):
    from qwixx_ai.model import network
    from qwixx_ai.phase105_correction import Correction, corrected_policy

    base, head = tmp_path / "base.pt", tmp_path / "head.pt"
    torch.save({"model": network(8).state_dict(), "obs_size": 8}, base)
    torch.save({"obs_size": 4097}, head)
    with pytest.raises(ValueError, match="correction observation size"):
        corrected_policy(base, head)
    torch.save({"obs_size": 8, "model": Correction(8).state_dict()}, head)
    assert callable(corrected_policy(base, head))


def test_checkpoint_rejects_sparse_tensor(tmp_path):
    path = tmp_path / "sparse.pt"
    value = torch.sparse_coo_tensor([[0]], [1.0], (2,))
    torch.save({"state": value}, path)
    with pytest.raises(ValueError, match="tensor layout"):
        io.read_checkpoint(path)


def test_checkpoint_bounds_logical_tensor_bytes(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    torch.save({"state": torch.zeros(1)}, path)
    # Expanded views can have tiny backing storage but large logical size.
    value = torch.zeros(1, dtype=torch.float64).expand(2048)
    monkeypatch.setattr(io, "MAX_BYTES", 8192)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {"state": value})
    with pytest.raises(ValueError, match="tensor schema"):
        io.read_checkpoint(path)
