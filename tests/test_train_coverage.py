"""Coverage tests for cerberus.train — untested code paths."""

from unittest.mock import MagicMock

import torch
from pytorch_lightning.callbacks import ModelCheckpoint

from cerberus.train import _save_model_pt


class TestSaveModelPt:
    def test_no_best_checkpoint_skips(self, tmp_path):
        """If no best checkpoint, skip export without error."""
        trainer = MagicMock()
        trainer.checkpoint_callback = None
        _save_model_pt(trainer, tmp_path)
        assert not (tmp_path / "model.pt").exists()

    def test_saves_stripped_state_dict(self, tmp_path):
        """Normal model: strips 'model.' prefix."""
        # Create a fake checkpoint
        ckpt_path = tmp_path / "best.ckpt"
        state_dict = {
            "model.layer.weight": torch.randn(10, 10),
            "model.layer.bias": torch.randn(10),
            "criterion.param": torch.randn(5),  # should be excluded
        }
        torch.save({"state_dict": state_dict}, ckpt_path)

        ckpt_callback = MagicMock(spec=ModelCheckpoint)
        ckpt_callback.best_model_path = str(ckpt_path)

        trainer = MagicMock()
        trainer.checkpoint_callback = ckpt_callback

        _save_model_pt(trainer, tmp_path)

        pt_path = tmp_path / "model.pt"
        assert pt_path.exists()
        loaded = torch.load(pt_path, weights_only=True)
        assert "layer.weight" in loaded
        assert "layer.bias" in loaded
        assert "criterion.param" not in loaded

    def test_strips_compile_prefix(self, tmp_path):
        """Compiled model: strips both 'model.' and '_orig_mod.' prefixes."""
        ckpt_path = tmp_path / "best.ckpt"
        state_dict = {
            "model._orig_mod.layer.weight": torch.randn(10, 10),
            "model._orig_mod.layer.bias": torch.randn(10),
        }
        torch.save({"state_dict": state_dict}, ckpt_path)

        ckpt_callback = MagicMock(spec=ModelCheckpoint)
        ckpt_callback.best_model_path = str(ckpt_path)

        trainer = MagicMock()
        trainer.checkpoint_callback = ckpt_callback

        _save_model_pt(trainer, tmp_path)

        pt_path = tmp_path / "model.pt"
        assert pt_path.exists()
        loaded = torch.load(pt_path, weights_only=True)
        assert "layer.weight" in loaded
        assert "layer.bias" in loaded
        # No _orig_mod prefix
        assert not any(k.startswith("_orig_mod.") for k in loaded)
