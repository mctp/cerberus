"""Exercise reference preparation offline, including both species' file sets."""

import gzip
from pathlib import Path

import pytest

from cerberus.download import GENOME_RESOURCES, download_reference_genome


@pytest.mark.parametrize("genome", ["mm10", "hg38"])
def test_download_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, genome: str
):
    requests: list[str] = []

    def download(url: str, dest: Path) -> None:
        requests.append(url)
        if dest.suffix == ".gz":
            with gzip.open(dest, "wt") as output:
                if dest.name.endswith(".fa.gz"):
                    output.write(">chr1\nACGTACGT\n")
                elif dest.name == "gap.txt.gz":
                    output.write("0\tchr1\t1\t5\t0\tN\t4\tgap\n")
                else:
                    output.write("chr1\t0\t1\n")
        else:
            dest.write_bytes(b"track")

    monkeypatch.setattr("cerberus.download._download_file", download)
    files = download_reference_genome(tmp_path, genome=genome)
    assert files["fasta"].name == f"{genome}.fa"
    assert files["fai"].is_file()
    assert files["blacklist"].name == "blacklist.bed"
    assert files["gaps"].name == "gaps.bed"
    assert files["gaps"].read_text() == "chr1\t1\t5\n"
    assert files["encode_cre"].name == "encode_cre.bb"
    if genome == "hg38":
        assert files["mappability"].name == "mappability.bw"
    else:
        assert "mappability" not in files
    expected = [url for url in GENOME_RESOURCES[genome].values() if url]
    assert sorted(requests) == sorted(expected)
    requests.clear()
    assert download_reference_genome(tmp_path, genome=genome) == files
    assert not requests
