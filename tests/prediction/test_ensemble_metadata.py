import logging

import yaml


class TestEnsembleMetadata:
    """Tests for update_ensemble_metadata edge cases."""

    def test_corrupt_metadata_warns(self, tmp_path):
        """Corrupt YAML triggers a warning and recovers."""
        import io

        from cerberus.model_ensemble import update_ensemble_metadata

        meta_path = tmp_path / "ensemble_metadata.yaml"
        meta_path.write_text(": :\\n  invalid: [yaml: {{{")

        # Capture log output directly via a temporary handler
        log_buffer = io.StringIO()
        handler = logging.StreamHandler(log_buffer)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("cerberus.model_ensemble")
        logger.addHandler(handler)
        try:
            update_ensemble_metadata(tmp_path, fold=5)
        finally:
            logger.removeHandler(handler)

        assert "Corrupt ensemble metadata" in log_buffer.getvalue()

        with open(meta_path) as f:
            meta = yaml.safe_load(f)
        assert meta["folds"] == [5]

    def test_idempotent_fold_addition(self, tmp_path):
        """Adding same fold twice does not duplicate it."""
        from cerberus.model_ensemble import update_ensemble_metadata

        update_ensemble_metadata(tmp_path, fold=0)
        update_ensemble_metadata(tmp_path, fold=0)

        with open(tmp_path / "ensemble_metadata.yaml") as f:
            meta = yaml.safe_load(f)
        assert meta["folds"] == [0]

    def test_sorted_output(self, tmp_path):
        """Folds are stored sorted."""
        from cerberus.model_ensemble import update_ensemble_metadata

        for fold in [3, 1, 4, 0, 2]:
            update_ensemble_metadata(tmp_path, fold=fold)

        with open(tmp_path / "ensemble_metadata.yaml") as f:
            meta = yaml.safe_load(f)
        assert meta["folds"] == [0, 1, 2, 3, 4]
