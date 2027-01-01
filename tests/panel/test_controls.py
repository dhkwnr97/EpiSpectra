"""``design/v2/panel/controls.tsv``: the windows of the positive controls."""

from pathlib import Path

from epispectra.panel.traits import load_controls

CONTROLS = Path(__file__).parents[2] / "design" / "v2" / "panel" / "controls.tsv"

# GRCh38, 1-based, as in section 5 of validation_datasets.md; kept apart from the file.
LEADS = {
    "SORT1": ("chr1", 109_274_968, "rs12740374"),
    "FTO": ("chr16", 53_767_042, "rs1421085"),
    "BCL11A": ("chr2", 60_490_908, "rs1427407"),
    "TNFAIP3": ("chr6", 137_908_903, "rs200820567"),
}


def test_each_window_is_500_kb_around_its_lead() -> None:
    header, *rows = [line.split("\t") for line in CONTROLS.read_text("utf-8").splitlines()]
    assert header == ["chrom", "start", "end", "name", "source"]
    windows = load_controls(CONTROLS)
    assert [row[3] for row in rows] == list(LEADS)
    for (chrom, start, end), row in zip(windows, rows, strict=True):
        lead_chrom, position, rsid = LEADS[row[3]]
        # BED is 0-based and half-open: the lead base is [position - 1, position).
        assert chrom == lead_chrom
        assert start == position - 1 - 500_000 and end == position + 500_000
        assert rsid in row[4] and "doi 10." in row[4]
