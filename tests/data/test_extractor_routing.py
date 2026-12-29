from unittest.mock import MagicMock

import pytest

from cerberus.signal import UniversalExtractor


class TestUniversalExtractorRouting:
    """Verify that UniversalExtractor routes files by extension correctly via the registry."""

    def _get_channel_cls_names(self, paths: dict[str, str]) -> dict[str, str]:
        """Instantiate UniversalExtractor with mocked extractors and return cls name per channel."""
        mock_bw = MagicMock()
        mock_bw.__name__ = "SignalExtractor"
        mock_bb = MagicMock()
        mock_bb.__name__ = "BigBedMaskExtractor"
        mock_bed = MagicMock()
        mock_bed.__name__ = "BedMaskExtractor"
        mock_bw_mem = MagicMock()
        mock_bw_mem.__name__ = "InMemorySignalExtractor"
        mock_bb_mem = MagicMock()
        mock_bb_mem.__name__ = "InMemoryBigBedMaskExtractor"

        from cerberus.signal import _EXTRACTOR_REGISTRY

        saved = dict(_EXTRACTOR_REGISTRY)
        try:
            _EXTRACTOR_REGISTRY.clear()
            _EXTRACTOR_REGISTRY[".bw"] = (mock_bw, mock_bw_mem)
            _EXTRACTOR_REGISTRY[".bigwig"] = (mock_bw, mock_bw_mem)
            _EXTRACTOR_REGISTRY[".bb"] = (mock_bb, mock_bb_mem)
            _EXTRACTOR_REGISTRY[".bigbed"] = (mock_bb, mock_bb_mem)
            _EXTRACTOR_REGISTRY[".bed"] = (mock_bed, None)
            _EXTRACTOR_REGISTRY[".bed.gz"] = (mock_bed, None)
            ext = UniversalExtractor(paths)  # type: ignore[arg-type]
        finally:
            _EXTRACTOR_REGISTRY.clear()
            _EXTRACTOR_REGISTRY.update(saved)
        return {name: ext._channel_to_cls[name].__name__ for name in ext.channels}

    def test_bed_gz_routed_to_bed(self):
        """Regression: .bed.gz files must go to the BED bucket, not BigWig."""
        routing = self._get_channel_cls_names({"peaks": "/data/peaks.bed.gz"})
        assert routing["peaks"] == "BedMaskExtractor"

    def test_plain_bed_routed_to_bed(self):
        routing = self._get_channel_cls_names({"peaks": "/data/peaks.bed"})
        assert routing["peaks"] == "BedMaskExtractor"

    def test_bigwig_routed_to_bw(self):
        routing = self._get_channel_cls_names({"signal": "/data/signal.bw"})
        assert routing["signal"] == "SignalExtractor"

    def test_bigbed_routed_to_bb(self):
        routing = self._get_channel_cls_names({"mask": "/data/mask.bb"})
        assert routing["mask"] == "BigBedMaskExtractor"

    def test_non_bed_gz_not_routed_to_bed(self):
        """Regression: arbitrary .gz files must NOT be misrouted to BED."""
        # .gz without .bed prefix should raise since no extractor is registered for .gz
        with pytest.raises(ValueError, match="No extractor registered"):
            self._get_channel_cls_names({"data": "/data/signal.foo.gz"})

    def test_mixed_routing(self):
        routing = self._get_channel_cls_names(
            {
                "bw_track": "/data/a.bw",
                "bed_track": "/data/b.bed.gz",
                "bb_track": "/data/c.bigbed",
                "plain_bed": "/data/d.bed",
            }
        )
        assert routing["bw_track"] == "SignalExtractor"
        assert routing["bed_track"] == "BedMaskExtractor"
        assert routing["bb_track"] == "BigBedMaskExtractor"
        assert routing["plain_bed"] == "BedMaskExtractor"
