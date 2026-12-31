# tests/test_katago_checkpoint.py
"""Tests for enhanced checkpoint with architecture metadata."""

import tempfile
from pathlib import Path

import pytest
import torch

from keisei.training.checkpoint import load_checkpoint, save_checkpoint
from keisei.training.model_registry import build_model
from keisei.training.models.se_resnet import SEResNetModel, SEResNetParams

pytestmark = pytest.mark.integration


@pytest.fixture
def model():
    params = SEResNetParams(
        num_blocks=2, channels=32, se_reduction=8,
        global_pool_channels=16, policy_channels=8,
        value_fc_size=32, score_fc_size=16, obs_channels=50,
    )
    return SEResNetModel(params)


def test_save_with_architecture_metadata(model):
    optimizer = torch.optim.Adam(model.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.pt"
        save_checkpoint(path, model, optimizer, 10, 100, architecture="se_resnet")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        assert ckpt["architecture"] == "se_resnet"
        restored = SEResNetModel(SEResNetParams(**ckpt["model_params"]))
        restored.load_state_dict(ckpt["model_state_dict"])
        assert restored.params == model.params


def test_mlp_checkpoint_keeps_layer_sizes_used_at_construction(tmp_path):
    widths = [8, 4]
    model = build_model("mlp", {"hidden_sizes": widths})
    widths[0] = 16
    path = tmp_path / "mlp.pt"
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), 1, 0, architecture="mlp")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["model_params"] == {"hidden_sizes": [8, 4]}


def test_load_with_architecture_check(model):
    optimizer = torch.optim.Adam(model.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.pt"
        save_checkpoint(path, model, optimizer, 10, 100, architecture="se_resnet")
        meta = load_checkpoint(path, model, optimizer, expected_architecture="se_resnet")
        assert meta["epoch"] == 10


def test_load_architecture_mismatch_raises(model):
    optimizer = torch.optim.Adam(model.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.pt"
        save_checkpoint(path, model, optimizer, 10, 100, architecture="se_resnet")
        with pytest.raises(ValueError, match="architecture mismatch"):
            load_checkpoint(path, model, optimizer, expected_architecture="resnet")


def test_load_legacy_checkpoint_no_architecture(model):
    """Old checkpoints without architecture field should load when no check requested."""
    optimizer = torch.optim.Adam(model.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": 5,
            "step": 50,
        }, path)
        meta = load_checkpoint(path, model, optimizer)
        assert meta["epoch"] == 5


class TestDDPCheckpoint:
    def test_save_records_world_size(self, tmp_path):
        """Checkpoint records world_size for DDP awareness."""
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters())
        path = tmp_path / "ckpt.pt"

        save_checkpoint(path, model, optimizer, epoch=1, step=100, world_size=4)

        ckpt = torch.load(path, weights_only=True)
        assert ckpt["world_size"] == 4

    def test_save_defaults_world_size_1(self, tmp_path):
        """Without world_size arg, defaults to 1."""
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters())
        path = tmp_path / "ckpt.pt"

        save_checkpoint(path, model, optimizer, epoch=1, step=100)

        ckpt = torch.load(path, weights_only=True)
        assert ckpt["world_size"] == 1

    def test_load_warns_on_world_size_mismatch(self, tmp_path, caplog):
        """Loading a checkpoint with different world_size logs a warning."""
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters())
        path = tmp_path / "ckpt.pt"

        save_checkpoint(path, model, optimizer, epoch=1, step=100, world_size=4)
        load_checkpoint(path, model, optimizer, current_world_size=2)
        assert "world_size mismatch" in caplog.text.lower()
