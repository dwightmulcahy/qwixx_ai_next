"""Dueling Q-network architecture regressions."""
import pytest
import torch

from qwixx_ai.env import ACTION_COUNT
from qwixx_ai.model import (
    DUELING_ARCH,
    export_policy,
    legacy_network,
    load,
    model_architecture,
    network,
    save,
)


def test_dueling_network_output_shape_and_zero_mean_advantage_composition():
    model=network(262)
    x=torch.zeros(262)
    q=model(x)
    assert q.shape==(ACTION_COUNT,)
    assert model_architecture(model)==DUELING_ARCH


def test_dueling_policy_export_has_separate_value_and_advantage_heads():
    payload=export_policy(network(262))
    assert payload["architecture"]==DUELING_ARCH
    assert len(payload["trunk"])==3
    assert len(payload["value"]["b"])==1
    assert len(payload["advantage"]["b"])==ACTION_COUNT


def test_save_load_preserves_dueling_architecture(tmp_path):
    path=tmp_path/"dueling.pt"
    model=network(262)
    save(model,path)
    restored=load(path)
    assert model_architecture(restored)==DUELING_ARCH
    assert restored(torch.zeros(262)).shape==(ACTION_COUNT,)


def test_legacy_checkpoint_loader_remains_available_for_research(tmp_path):
    path=tmp_path/"legacy.pt"
    old=legacy_network(262)
    torch.save({"model":old.state_dict(),"obs_size":262},path)
    restored=load(path)
    assert model_architecture(restored)=="mlp-v1"
    assert restored(torch.zeros(262)).shape==(ACTION_COUNT,)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("factory", [network, legacy_network])
def test_checkpoint_rejects_nonfinite_parameters(tmp_path, value, factory):
    path = tmp_path / "invalid.pt"
    model = factory(262)
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] = value
    save(model, path)
    with pytest.raises(ValueError, match="non-finite model parameters"):
        load(path)


@pytest.mark.parametrize("size", [None, True, 0, -1, 4097, 2**63, "262", 262.0])
def test_checkpoint_rejects_invalid_size_before_allocation(tmp_path, monkeypatch, size):
    from qwixx_ai import model as module
    path = tmp_path / "invalid.pt"
    torch.save({"obs_size": size, "model": {}, "architecture": DUELING_ARCH}, path)
    def unexpected_allocation(*args):
        pytest.fail("Invalid metadata reached model allocation")
    monkeypatch.setattr(module, "network", unexpected_allocation)
    with pytest.raises(ValueError, match="observation size"):
        load(path)


@pytest.mark.parametrize("payload", [[], {"obs_size": 262}, {"obs_size": 262, "model": []}, {"obs_size": 262, "model": {1: torch.zeros(1)}}])
def test_checkpoint_rejects_invalid_mappings(tmp_path, payload):
    path = tmp_path / "invalid.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="mapping"):
        load(path)


@pytest.mark.parametrize("factory", [network, legacy_network])
@pytest.mark.parametrize("change", ["missing", "extra", "dtype", "shape", "scalar", "sparse"])
def test_reject_incompatible_state_before_copy(tmp_path, factory, change, monkeypatch):
    weights = factory(262).state_dict()
    key = next(iter(weights))
    if change == "missing":
        del weights[key]
    elif change == "extra":
        weights["unexpected"] = torch.zeros(1)
    elif change == "dtype":
        weights[key] = weights[key].double()
    elif change == "shape":
        weights[key] = weights[key].flatten()
    elif change == "scalar":
        weights[key] = 0
    else:
        weights[key] = weights[key].to_sparse()
    path = tmp_path / "incompatible.pt"
    torch.save({"model": weights, "obs_size": 262}, path)
    monkeypatch.setattr(torch.nn.Module, "load_state_dict",
                        lambda *args: pytest.fail("invalid weights reached copy"))
    error = "Unsupported checkpoint tensor layout" if change == "sparse" else "keys|tensor schema"
    with pytest.raises(ValueError, match=error):
        load(path)
