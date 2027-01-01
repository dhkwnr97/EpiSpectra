"""A synthetic annotation bundle with the schema of the real one.

Every chromosome of the genome gets a cCRE every 5 kb and a gene every 100 kb. With
``B = k * 100_000`` for gene ``k`` of a chromosome (0-based, half-open):

- cCRE ``i`` starts at ``i * 5000 + 1000`` and is 150 to 350 bases long,
- the gene is ``[B + 1100, B + 41100)``, on ``+`` for even ``k`` and ``-`` for odd ``k``,
  so its TSS lies in the PLS cCRE at ``B + 1000`` or ``B + 41000``,
- its CDS exons are ``[B + 12000, B + 12200)`` and ``[B + 22000, B + 22200)``, and the
  splice sites are the first and last two bases of the intron between them.

All values are random or planted. The bundle holds no AlphaGenome output.
"""

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.core.theta import prespecified_theta, save_theta_frozen
from epispectra.m0.refseq import RefGenome
from epispectra.provenance import sha256_file

_GROUPS = ("b_cell", "hepatocyte", "t_cell")
_MARKS = ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")
_NULL = -1  # a mark that no biosample of the group has
# Index, name, ontology term, group and the marks that the biosample lacks.
_BIOSAMPLES: tuple[tuple[int, str, str, str, tuple[str, ...]], ...] = (
    (0, "B cell 1", "CL:0000236", "b_cell", ()),
    (1, "B cell 2", "CL:0000236", "b_cell", ()),
    (2, "B cell 3", "CL:0000236", "b_cell", ("h3k27ac",)),
    (3, "T cell 1", "CL:0000084", "t_cell", ()),
    (4, "T cell 2", "CL:0000084", "t_cell", ("h3k4me1",)),
    (5, "hepatocyte 1", "CL:0000182", "hepatocyte", ("h3k27me3",)),
)

_CCRE_STEP = 5_000
_CCRE_FIRST = 1_000
_CCRE_MAX_LENGTH = 350
_GENE_STEP = 100_000
_GENE_FIRST = 1_100
_GENE_END = 41_100

# Spot name -> (chrom, cCRE index, q of all marks in (b_cell, hepatocyte, t_cell)).
_CCRE_SPOTS: dict[str, tuple[str, int, tuple[int, int, int]]] = {
    "active_enhancer": ("chr1", 105, (255, 0, 0)),
    "inactive_enhancer": ("chr1", 185, (0, 0, 0)),
    "active_promoter": ("chr1", 240, (230, 204, 153)),
    "linked_enhancer": ("chr1", 345, (204, 0, 0)),
    "linked_elsewhere": ("chr2", 125, (0, 204, 0)),
}
_CCRE_SPOT_OFFSET = 100  # of the spot from the start of its cCRE, 0-based
# Spots that are not in a cCRE, as (chrom, 1-based pos).
_OTHER_SPOTS: dict[str, tuple[str, int]] = {
    "cds": ("chr2", 1_012_101),
    "splice_site": ("chr1", 2_212_201),
    "no_ccre": ("chr2", 1_528_501),
}
_LINK_BIOSAMPLES = {"linked_enhancer": (0, 1), "linked_elsewhere": (5,)}
# Motif id, factor names and consensus sequence.
_MOTIFS = (
    ("MINI0001", ["JUN", "FOS"], "TGACTCA"),
    ("MINI0002", ["GATA1"], "CAGATAAGG"),
    ("MINI0003", ["MYC", "MAX"], "GGCCACGTGCC"),
)


@dataclass(frozen=True)
class MiniBundle:
    root: Path
    spots: dict[str, tuple[str, int]]  # name -> (chrom, 1-based pos)


def _spots() -> dict[str, tuple[str, int]]:
    in_ccre = {
        name: (chrom, index * _CCRE_STEP + _CCRE_FIRST + _CCRE_SPOT_OFFSET + 1)
        for name, (chrom, index, _) in _CCRE_SPOTS.items()
    }
    return in_ccre | _OTHER_SPOTS


def _ccre_class(index: int) -> str:
    place = index % (_GENE_STEP // _CCRE_STEP)
    if place in (0, 8):
        return "PLS"
    if place in (1, 2):
        return "pELS"
    return "CTCF-only" if index % 5 == 4 else "dELS"


def _ccre_table(lengths: dict[str, int], rng: np.random.Generator) -> pl.DataFrame:
    rows: list[tuple[str, int, int, str]] = []
    for chrom in sorted(lengths):
        count = max(0, (lengths[chrom] - _CCRE_FIRST - _CCRE_MAX_LENGTH) // _CCRE_STEP + 1)
        widths = rng.integers(150, _CCRE_MAX_LENGTH + 1, size=count).tolist()
        for index, width in enumerate(widths):
            start = index * _CCRE_STEP + _CCRE_FIRST
            rows.append((chrom, start, start + width, _ccre_class(index)))
    table = pl.DataFrame(rows, schema=["chrom", "start", "end", "ccre_class"], orient="row")
    return table.select(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("ccre_idx"),
        pl.format("EH38MINI{}", pl.int_range(pl.len())).alias("ccre_id"),
        "chrom",
        "start",
        "end",
        "ccre_class",
    )


def _gene_tables(lengths: dict[str, int]) -> dict[str, pl.DataFrame]:
    genes: list[dict[str, object]] = []
    tss: list[dict[str, object]] = []
    exons: list[dict[str, object]] = []
    splice: list[dict[str, object]] = []
    for chrom in sorted(lengths):
        for number in range((lengths[chrom] - _GENE_END) // _GENE_STEP + 1):
            base = number * _GENE_STEP
            strand = "+" if number % 2 == 0 else "-"
            gene: dict[str, object] = {"gene_id": f"ENSGMINI{len(genes) + 1:05d}", "chrom": chrom}
            start, end = base + _GENE_FIRST, base + _GENE_END
            genes.append(
                gene
                | {
                    "gene_symbol": f"MINI{len(genes) + 1}",
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "gene_type": "protein_coding",
                }
            )
            tss.append(gene | {"pos": start + 1 if strand == "+" else end, "strand": strand})
            for first in (base + 12_000, base + 22_000):
                exons.append(gene | {"start": first, "end": first + 200, "is_cds": True})
            for first in (base + 12_200, base + 21_998):
                splice.append(gene | {"start": first, "end": first + 2})
    return {
        "genes": pl.DataFrame(genes).select(
            "gene_id", "gene_symbol", "chrom", "start", "end", "strand", "gene_type"
        ),
        "tss": pl.DataFrame(tss).select("gene_id", "chrom", "pos", "strand"),
        "exons": pl.DataFrame(exons).select("gene_id", "chrom", "start", "end", "is_cds"),
        "splice_sites": pl.DataFrame(splice).select("gene_id", "chrom", "start", "end"),
    }


def _signal(
    ccre: pl.DataFrame, spot_rows: dict[str, int], rng: np.random.Generator
) -> NDArray[np.int16]:
    """q of shape (group, cCRE, mark), ``_NULL`` where the group lacks the mark.

    A cCRE is active in a group with probability 0.2, independently of the other
    groups; access and H3K27ac are at or above 128 exactly in the active ones.
    """
    shape = (len(_GROUPS), ccre.height)
    active = rng.random(shape) < 0.2
    q = rng.integers(0, 256, size=(*shape, len(_MARKS)), dtype=np.int16)
    for mark in ("access", "h3k27ac"):
        low = rng.integers(0, 128, size=shape, dtype=np.int16)
        q[:, :, _MARKS.index(mark)] = low + 128 * active
    ctcf = ccre["ccre_class"].to_numpy() == "CTCF-only"
    q[:, ctcf, _MARKS.index("ctcf")] = rng.integers(
        192, 256, size=(len(_GROUPS), int(ctcf.sum())), dtype=np.int16
    )
    for name, row in spot_rows.items():
        q[:, row, :] = np.array(_CCRE_SPOTS[name][2], dtype=np.int16)[:, None]
    for number, group in enumerate(_GROUPS):
        for column, mark in enumerate(_MARKS):
            if all(mark in lacks for *_, member, lacks in _BIOSAMPLES if member == group):
                q[number, :, column] = _NULL
    return q


def _nullable(values: NDArray[np.int16]) -> pl.Series:
    return pl.Series(values).replace(_NULL, None).cast(pl.UInt8)


def _signal_table(q: NDArray[np.int16]) -> pl.DataFrame:
    """The rows of every group and of ``all``, its maximum over the groups."""
    frames: list[pl.DataFrame] = []
    everything = np.concatenate([q, q.max(axis=0, keepdims=True)])
    for group, values in sorted(zip((*_GROUPS, "all"), everything, strict=True)):
        n_ccre = values.shape[0]
        columns = {f"q_{mark}": _nullable(values[:, i]) for i, mark in enumerate(_MARKS)}
        frames.append(
            pl.DataFrame(
                {"ccre_idx": np.arange(n_ccre, dtype=np.uint32), "group": [group] * n_ccre}
                | columns
            )
        )
    return pl.concat(frames)


def _biosample_table() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "biosample_idx": index,
                "biosample_id": f"MINIBS{index:03d}",
                "name": name,
                "ontology_id": term,
                "group": group,
            }
            | {f"has_{mark}": mark not in lacks for mark in _MARKS}
            for index, name, term, group, lacks in _BIOSAMPLES
        ]
    ).with_columns(pl.col("biosample_idx").cast(pl.UInt16))


def _group_table(biosamples: pl.DataFrame) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for group in (*_GROUPS, "all"):
        members = biosamples if group == "all" else biosamples.filter(group=group)
        row: dict[str, object] = {
            "group": group,
            "family": "all" if group == "all" else "liver" if group == "hepatocyte" else "immune",
            "curated": group != "all",
            "description": f"synthetic group {group}",
            "n_biosamples": members.height,
        }
        rows.append(row | {f"n_{mark}": int(members[f"has_{mark}"].sum()) for mark in _MARKS})
    return pl.DataFrame(rows)


def _top_table(q: NDArray[np.int16], biosamples: pl.DataFrame) -> pl.DataFrame:
    """The three biosamples with the largest access or H3K27ac of each cCRE.

    A biosample has the value of its group for the marks that it has.
    """
    n_ccre = q.shape[1]
    frames: list[pl.DataFrame] = []
    for sample in biosamples.iter_rows(named=True):
        group = _GROUPS.index(sample["group"])
        columns: dict[str, pl.Series] = {}
        for mark in ("access", "h3k27ac"):
            values = q[group, :, _MARKS.index(mark)]
            if not sample[f"has_{mark}"]:
                values = np.full(n_ccre, _NULL, dtype=np.int16)
            columns[f"q_{mark}"] = _nullable(values)
        frames.append(
            pl.DataFrame(
                {
                    "ccre_idx": np.arange(n_ccre, dtype=np.uint32),
                    "biosample_idx": np.full(n_ccre, sample["biosample_idx"], dtype=np.uint16),
                }
                | columns
            )
        )
    return (
        pl.concat(frames)
        .sort(
            "ccre_idx",
            pl.max_horizontal("q_access", "q_h3k27ac"),
            "biosample_idx",
            descending=[False, True, False],
            nulls_last=True,
        )
        .with_columns(rank=(pl.int_range(pl.len()).over("ccre_idx") + 1).cast(pl.UInt8))
        .filter(pl.col("rank") <= 3)
        .select("ccre_idx", "rank", "biosample_idx", "q_access", "q_h3k27ac")
    )


def _link_tables(
    ccre: pl.DataFrame,
    genes: pl.DataFrame,
    spot_rows: dict[str, int],
    rng: np.random.Generator,
) -> dict[str, pl.DataFrame]:
    """Links of 20% of the dELS of each chromosome, and those of the two linked spots."""
    gene_ids: dict[tuple[str, int], str] = {
        (chrom, start // _GENE_STEP): gene_id
        for chrom, start, gene_id in genes.select("chrom", "start", "gene_id").iter_rows()
    }
    spot_indices = set(spot_rows.values())
    schema = {
        "start": pl.Int64,
        "end": pl.Int64,
        "gene_id": pl.String,
        "biosample_idx": pl.UInt16,
        "score": pl.Float32,
    }
    tables: dict[str, pl.DataFrame] = {}
    for chrom in ccre["chrom"].unique().sort().to_list():
        distal = ccre.filter(chrom=chrom, ccre_class="dELS")
        planted = {
            spot_rows[name]: samples
            for name, samples in _LINK_BIOSAMPLES.items()
            if _CCRE_SPOTS[name][0] == chrom
        }
        others = [i for i in distal["ccre_idx"].to_list() if i not in spot_indices]
        count = round(0.2 * distal.height) - len(planted)
        linked = {int(i) for i in rng.choice(others, size=max(0, count), replace=False)}
        rows: list[tuple[int, int, str, int, float]] = []
        last = max(number for name, number in gene_ids if name == chrom)
        for index in sorted(linked | planted.keys()):
            start, end = ccre.row(index)[3:5]
            gene_id = gene_ids[chrom, min(start // _GENE_STEP, last)]
            samples = planted.get(index) or (int(rng.integers(len(_BIOSAMPLES))),)
            rows += [(start, end, gene_id, s, float(rng.uniform(0.2, 1.0))) for s in samples]
        tables[chrom] = pl.DataFrame(rows, schema=schema, orient="row")
    return tables


def _write_motifs(directory: Path) -> None:
    matrices: list[NDArray[np.float32]] = []
    rows: list[dict[str, object]] = []
    offset = 0
    for motif_id, names, consensus in _MOTIFS:
        probability = np.full((len(consensus), 4), 0.05)
        probability[np.arange(len(consensus)), ["ACGT".index(b) for b in consensus]] = 0.85
        matrix = np.log2(probability / 0.25).astype(np.float32)
        matrices.append(matrix)
        rows.append(
            {
                "motif_id": motif_id,
                "tf_names": names,
                "length": len(consensus),
                "offset": offset,
                "threshold": float(matrix.max(axis=1).sum()) - 2,
                "excluded": False,
            }
        )
        offset += len(consensus)
    directory.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(directory / "motifs.parquet")
    # np.savez stamps the archive with the current time, so the archive is written here.
    array = io.BytesIO()
    np.lib.format.write_array(array, np.concatenate(matrices))
    with zipfile.ZipFile(directory / "pwms.npz", "w") as archive:
        entry = zipfile.ZipInfo("logodds.npy", date_time=(1980, 1, 1, 0, 0, 0))
        archive.writestr(entry, array.getvalue())
    (directory / "release.json").write_text(
        json.dumps({"n_matrices": len(rows), "release": "mini"}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_recipe(root: Path) -> None:
    """A recipe of the right form; its sources do not exist."""
    columns = {"chrom": "chr", "start": "start", "end": "end", "gene_id": "gene", "score": "score"}
    recipe = {
        "schema": 1,
        "epispectra_version": "mini",
        "built_with": {"polars": "mini"},
        "motifs": {"release": "mini"},
        "signals": {
            "top_k": 3,
            "matrices": {
                "access": {
                    "source": "https://example.org/dnase.txt.gz",
                    "layout": {"key_kind": "ccre", "key_column": 0},
                    "columns": {"label": "MINI"},
                }
            },
        },
        "e2g": {"threshold": 0.5, "layout": columns, "files": {}},
    }
    (root / "build_recipe.json").write_text(
        json.dumps(recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _write_manifest(root: Path, major: int) -> None:
    files = {
        path.relative_to(root).as_posix(): {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "bundle_manifest.json"
    }
    manifest = {
        "bundle_version": f"{major}.0.0-mini",
        "schema_major": major,
        "doi": None,
        "created": "2027-01-01T00:00:00Z",
        "files": files,
        "optional": ["ccre_signal/", "compartments.parquet"],
        "notes": ["Synthetic test bundle: no real data and no AlphaGenome output."],
    }
    (root / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _overlaps(table: pl.DataFrame, chrom: str, pos: int) -> bool:
    """Whether the 1-based position lies in an interval of the table."""
    inside = (pl.col("chrom") == chrom) & (pl.col("start") < pos) & (pl.col("end") >= pos)
    return not table.filter(inside).is_empty()


def _check_promises(tables: dict[str, pl.DataFrame], links: dict[str, pl.DataFrame]) -> None:
    """Fail if the tables to be written do not hold what the tests of later steps rely on.

    The promised values are stated here, apart from the ones the generator plants.
    """
    spots = _spots()
    assert {chrom for chrom, _ in spots.values()} <= {"chr1", "chr2"}
    assert len({pos for _, pos in spots.values()}) == len(spots)
    # q of every mark in (b_cell, hepatocyte, t_cell).
    promised_q = {
        "active_enhancer": (255, 0, 0),
        "inactive_enhancer": (0, 0, 0),
        "active_promoter": (230, 204, 153),
        "linked_enhancer": (204, 0, 0),
        "linked_elsewhere": (0, 204, 0),
    }
    promised_links = {"linked_enhancer": {"b_cell"}, "linked_elsewhere": {"hepatocyte"}}
    biosamples = tables["biosamples"]
    group_of = dict(biosamples.select("biosample_idx", "group").iter_rows())
    # A group has a null mark where none of its biosamples has the mark.
    missing = {
        (group, mark)
        for group in _GROUPS
        for mark in _MARKS
        if not biosamples.filter(group=group)[f"has_{mark}"].any()
    }
    for name, (chrom, pos) in spots.items():
        here = (pl.col("start") < pos) & (pl.col("end") >= pos)
        ccre = tables["ccre"].filter((pl.col("chrom") == chrom) & here)
        assert ccre.height == (name in promised_q), name
        cds = tables["exons"].filter("is_cds")
        assert _overlaps(cds, chrom, pos) == (name == "cds"), name
        assert _overlaps(tables["splice_sites"], chrom, pos) == (name == "splice_site"), name
        linked = {group_of[i] for i in links[chrom].filter(here)["biosample_idx"].to_list()}
        assert linked == promised_links.get(name, set()), name
        if name not in promised_q:
            continue
        rows = tables["ccre_group_signal"].filter(ccre_idx=ccre["ccre_idx"].item())
        written = {row["group"]: row for row in rows.iter_rows(named=True)}
        assert rows.height == 4 and set(written) == {*_GROUPS, "all"}, name
        for mark in _MARKS:
            expected = {
                group: None if (group, mark) in missing else value
                for group, value in zip(_GROUPS, promised_q[name], strict=True)
            }
            # "all" is the maximum over the groups that have the mark.
            expected["all"] = max((v for v in expected.values() if v is not None), default=None)
            found = {group: written[group][f"q_{mark}"] for group in expected}
            assert found == expected, (name, mark)
        if name == "active_promoter":
            assert ccre["ccre_class"].item() == "PLS", name
            assert not tables["tss"].filter(chrom=chrom, pos=pos).is_empty(), name


def make_mini_bundle(dir: Path, genome: RefGenome, seed: int = 0, major: int = 2) -> MiniBundle:
    """Write the bundle to ``dir / "bundle"``; the same arguments give the same bytes."""
    lengths = genome.lengths()
    spots = _spots()
    for chrom, pos in spots.values():
        if lengths.get(chrom, 0) < pos + _CCRE_MAX_LENGTH:
            raise ValueError(f"the genome needs {chrom} to reach position {pos}")
    rng = np.random.default_rng(seed)
    root = dir / "bundle"
    (root / "e2g_links").mkdir(parents=True, exist_ok=True)

    ccre = _ccre_table(lengths, rng)
    spot_rows = {
        name: ccre.filter(chrom=chrom, start=index * _CCRE_STEP + _CCRE_FIRST)["ccre_idx"].item()
        for name, (chrom, index, _) in _CCRE_SPOTS.items()
    }
    q = _signal(ccre, spot_rows, rng)
    biosamples = _biosample_table()
    genes = _gene_tables(lengths)
    links = _link_tables(ccre, genes["genes"], spot_rows, rng)
    tables = genes | {
        "ccre": ccre,
        "groups": _group_table(biosamples),
        "biosamples": biosamples,
        "ccre_group_signal": _signal_table(q),
        "ccre_top_biosamples": _top_table(q, biosamples),
    }
    _check_promises(tables, links)

    for name, table in tables.items():
        table.write_parquet(root / f"{name}.parquet")
    for chrom, table in links.items():
        table.write_parquet(root / "e2g_links" / f"{chrom}.parquet")
    save_theta_frozen(prespecified_theta(), root / "theta_frozen.json", estimation=None)
    transform = {
        "schema": 1,
        "version": "mini",
        "source": "avi",
        "input_scale": "quantile",
        "cut": 0.9,
    }
    (root / "ag_transform.json").write_text(
        json.dumps(transform, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    _write_motifs(root / "motifs")
    _write_recipe(root)
    _write_manifest(root, major)
    return MiniBundle(root=root, spots=spots)
