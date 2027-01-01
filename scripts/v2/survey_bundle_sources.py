"""Check the public source files of the annotation bundle, reading metadata only.

For every file in ``FILE_SOURCES`` it sends an HTTP HEAD (or, if that gives no size, a
request for one byte) and records status, size and last-modified. For every query in
``ENCODE_QUERIES`` it reads the ENCODE search API and records counts and summed sizes.
No data file is downloaded, no credential is sent, and a source that fails is listed in
the report without stopping the run. An ENCODE answer that is cut off, or that has files
without a size, is listed as failed too: its sums are partial.

Usage:
    uv run python scripts/v2/survey_bundle_sources.py \
        --out design/v2/measurements/bundle_sources.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

import httpx

ENCODE = "https://www.encodeproject.org"
USER_AGENT = "bundle-source-survey"
TIMEOUT_SECONDS = 120.0
MAX_LISTED_FILES = 100


@dataclass(frozen=True)
class FileSource:
    """One file on a web server. ``head_only`` forbids the one-byte fallback request."""

    component: str
    name: str
    url: str
    head_only: bool = False


@dataclass(frozen=True)
class EncodeQuery:
    """One ENCODE search. ``kind`` says how to summarise it: files, annotations or count."""

    component: str
    name: str
    kind: str
    params: tuple[tuple[str, str], ...]


# --- The URL table. Correct a source here. ------------------------------------------

_WENGLAB = "https://downloads.wenglab.org"
_GENCODE = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50"
_UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath"
_KGP = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage"
_KGP_PHASED = f"{_KGP}/working/20220422_3202_phased_SNV_INDEL_SV"
_MATRICES = {
    "dnase_signal": "ENCFF434ORT",
    "dnase_zscore": "ENCFF833CSA",
    "h3k4me3_signal": "ENCFF015SIE",
    "h3k4me3_zscore": "ENCFF508PCP",
    "h3k27ac_signal": "ENCFF701TDA",
    "h3k27ac_zscore": "ENCFF560UZM",
    "ctcf_signal": "ENCFF590RSL",
    "ctcf_zscore": "ENCFF392IXG",
}

FILE_SOURCES: tuple[FileSource, ...] = (
    FileSource("ccre", "ccre_bed", f"{_WENGLAB}/Registry-V4/GRCh38-cCREs.bed"),
    FileSource("ccre", "ccre_ctcf_bound_bed", f"{_WENGLAB}/GRCh38-cCREs.CTCF-bound.bed"),
    *(
        FileSource(
            "ccre_signal",
            f"matrix_{name}",
            f"{ENCODE}/files/{accession}/@@download/{accession}.txt.gz",
        )
        for name, accession in _MATRICES.items()
    ),
    FileSource("genes", "gencode_basic_gtf", f"{_GENCODE}/gencode.v50.basic.annotation.gtf.gz"),
    FileSource("genes", "gencode_md5sums", f"{_GENCODE}/MD5SUMS"),
    FileSource(
        "motifs",
        "jaspar_pfms",
        "https://jaspar.elixir.no/download/data/2026/CORE/"
        "JASPAR2026_CORE_vertebrates_non-redundant_pfms_jaspar.txt",
    ),
    FileSource("reference", "hg38_fasta", f"{_UCSC}/hg38/bigZips/hg38.fa.gz"),
    FileSource("reference", "hg38_md5sums", f"{_UCSC}/hg38/bigZips/md5sum.txt"),
    # UCSC chain files carry a licence that downloading them accepts: HEAD only.
    FileSource(
        "reference",
        "hg19_to_hg38_chain",
        f"{_UCSC}/hg19/liftOver/hg19ToHg38.over.chain.gz",
        head_only=True,
    ),
    FileSource("reference", "liftover_md5sums", f"{_UCSC}/hg19/liftOver/md5sum.txt"),
    FileSource(
        "validation", "kgp_pedigree", f"{_KGP}/20130606_g1k_3202_samples_ped_population.txt"
    ),
    *(
        FileSource(
            "validation",
            f"kgp_chr{chrom}{suffix}",
            f"{_KGP_PHASED}/1kGP_high_coverage_Illumina.chr{chrom}"
            f".filtered.SNV_INDEL_SV_phased_panel.vcf.gz{suffix}",
        )
        for chrom in range(1, 23)
        for suffix in ("", ".tbi")
    ),
)

_FILE_FIELDS = (
    "accession",
    "file_size",
    "preferred_default",
    "dataset",
    "biological_replicates",
    "biosample_ontology.term_name",
)
_ANNOTATION_FIELDS = (
    "accession",
    "biosample_ontology.term_name",
    "files.accession",
    "files.file_size",
    "files.file_format",
    "files.output_type",
    "files.status",
    "files.assembly",
    "files.preferred_default",
)


def _search(kind: str, filters: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    base = [*filters, ("assembly", "GRCh38"), ("status", "released")]
    if kind == "count":
        return (*base, ("limit", "0"))
    fields = _FILE_FIELDS if kind == "files" else _ANNOTATION_FIELDS
    return (*base, *(("field", f) for f in fields), ("limit", "all"))


def _query(component: str, name: str, kind: str, filters: Sequence[tuple[str, str]]) -> EncodeQuery:
    return EncodeQuery(component, name, kind, _search(kind, filters))


def _bigwigs(name: str, output_type: str, *extra: tuple[str, str]) -> EncodeQuery:
    filters = [("type", "File"), ("file_format", "bigWig"), ("output_type", output_type), *extra]
    return _query("ccre_signal", name, "files", filters)


_FOLD = "fold change over control"

ENCODE_QUERIES: tuple[EncodeQuery, ...] = (
    *(
        _bigwigs(f"bigwig_{mark}", _FOLD, ("target.label", mark))
        for mark in ("H3K4me1", "H3K27me3", "H3K27ac", "H3K4me3", "CTCF")
    ),
    _bigwigs("bigwig_DNase", "read-depth normalized signal", ("assay_title", "DNase-seq")),
    _bigwigs("bigwig_ATAC", _FOLD, ("assay_title", "ATAC-seq")),
    _query(
        "ccre_signal",
        "signal_matrix_annotations",
        "annotations",
        [("type", "Annotation"), ("annotation_type", "regulatory elements signal matrix")],
    ),
    _query(
        "e2g_links",
        "encode_re2g_annotations",
        "annotations",
        [
            ("type", "Annotation"),
            ("annotation_type", "element gene regulatory interaction predictions"),
            ("software_used.software.name", "distal-regulation-encode_re2g"),
        ],
    ),
    _query(
        "compartments",
        "compartment_bigwigs",
        "files",
        [("type", "File"), ("output_type", "genome compartments")],
    ),
    _query(
        "ccre",
        "ccre_annotation_count",
        "count",
        [("type", "Annotation"), ("annotation_type", "candidate Cis-Regulatory Elements")],
    ),
)

# --- Pure parts ---------------------------------------------------------------------


def encode_url(params: Sequence[tuple[str, str]]) -> str:
    """The ENCODE search URL that returns JSON for these parameters, in order."""
    return f"{ENCODE}/search/?{urlencode([*params, ('format', 'json')])}"


def _biosample_terms(row: Mapping[str, Any]) -> list[str]:
    value: Any = row.get("biosample_ontology") or []
    items = cast("list[Mapping[str, Any]]", value if isinstance(value, list) else [value])
    return [str(item["term_name"]) for item in items if item.get("term_name")]


def _count_and_bytes(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {"files": len(rows), "bytes": sum(int(r.get("file_size") or 0) for r in rows)}


def _preference(row: Mapping[str, Any]) -> tuple[bool, int, int]:
    replicates: Sequence[Any] = row.get("biological_replicates") or []
    return (
        bool(row.get("preferred_default")),
        len(replicates),
        int(row.get("file_size") or 0),
    )


def summarise_files(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Counts and summed sizes of a ``type=File`` answer.

    ``one_per_experiment`` takes from each experiment the file marked preferred_default,
    else the one with the most replicates, else the largest.
    """
    rows = cast("list[Mapping[str, Any]]", payload.get("@graph", []))
    total = int(payload.get("total", len(rows)))
    best: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        dataset = str(row.get("dataset"))
        if dataset not in best or _preference(row) > _preference(best[dataset]):
            best[dataset] = row
    return {
        "total": total,
        "returned": len(rows),
        "truncated": len(rows) < total,
        "bytes": _count_and_bytes(rows)["bytes"],
        "without_size": sum(not r.get("file_size") for r in rows),
        "experiments": len(best),
        "biosample_terms": len({t for r in rows for t in _biosample_terms(r)}),
        "preferred_default": _count_and_bytes([r for r in rows if r.get("preferred_default")]),
        "one_per_experiment": _count_and_bytes(list(best.values())),
    }


def summarise_annotations(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Released GRCh38 files of a ``type=Annotation`` answer, grouped by output type."""
    rows = cast("list[Mapping[str, Any]]", payload.get("@graph", []))
    total = int(payload.get("total", len(rows)))
    files = [
        f
        for row in rows
        for f in cast("list[Mapping[str, Any]]", row.get("files", []))
        if f.get("assembly") == "GRCh38" and f.get("status") == "released"
    ]
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for f in files:
        kind = "preferred_default" if f.get("preferred_default") else "other"
        groups.setdefault(f"{f.get('output_type')}, {kind}", []).append(f)
    summary: dict[str, Any] = {
        "total": total,
        "returned": len(rows),
        "truncated": len(rows) < total,
        "biosample_terms": len({t for r in rows for t in _biosample_terms(r)}),
        "without_size": sum(not f.get("file_size") for f in files),
        "groups": {key: _count_and_bytes(group) for key, group in sorted(groups.items())},
    }
    if len(files) <= MAX_LISTED_FILES:
        keys = ("accession", "output_type", "file_format", "file_size")
        summary["files"] = [{k: f.get(k) for k in keys} for f in files]
    return summary


def incomplete_reason(summary: Mapping[str, Any]) -> str | None:
    """Why the sums of a files or annotations summary are partial, or None if they are not."""
    reasons: list[str] = []
    if summary["truncated"]:
        reasons.append(f"{summary['returned']} of {summary['total']} rows returned")
    if summary["without_size"]:
        reasons.append(f"{summary['without_size']} files without a size")
    return f"incomplete answer: {', '.join(reasons)}" if reasons else None


def read_size(status: int, headers: httpx.Headers) -> tuple[int | None, str | None]:
    """File size and last-modified from a HEAD answer or a one-byte range answer."""
    modified = headers.get("last-modified")
    if status == 206:
        text = headers.get("content-range", "").rpartition("/")[2]
    elif status == 200:
        text = headers.get("content-length", "")
    else:
        return None, None
    return (int(text) if text.isdigit() else None), modified


# --- Requests -----------------------------------------------------------------------


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """A client with a generic name and no credentials.

    ``identity`` encoding keeps Content-Length equal to the size of the file.
    """
    return httpx.Client(
        transport=transport,
        timeout=TIMEOUT_SECONDS,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
    )


def probe_file(client: httpx.Client, source: FileSource) -> dict[str, Any]:
    """Status, size and last-modified of one file, without reading its body."""
    record: dict[str, Any] = {
        "component": source.component,
        "name": source.name,
        "url": source.url,
        "final_url": None,
        "method": None,
        "status": None,
        "bytes": None,
        "last_modified": None,
        "error": None,
    }
    attempts: list[tuple[str, str, dict[str, str]]] = [("HEAD", "HEAD", {})]
    if not source.head_only:
        attempts.append(("GET range", "GET", {"Range": "bytes=0-0"}))
    for label, method, headers in attempts:
        try:
            # Streamed so that a server that ignores Range cannot send the whole file.
            with client.stream(method, source.url, headers=headers) as response:
                status = response.status_code
                size, modified = read_size(status, response.headers)
                final_url = str(response.url.copy_with(query=None))  # drop signed queries
        except httpx.HTTPError as exc:
            record.update(method=label, error=f"{type(exc).__name__}: {exc}")
            continue
        record.update(
            method=label,
            status=status,
            bytes=size,
            last_modified=modified,
            final_url=final_url,
            error=None if size is not None else f"no size in the answer (HTTP {status})",
        )
        if size is not None:
            break
    return record


def run_query(client: httpx.Client, query: EncodeQuery) -> dict[str, Any]:
    """Run one ENCODE search and summarise its answer."""
    url = encode_url(query.params)
    record: dict[str, Any] = {
        "component": query.component,
        "name": query.name,
        "url": url,
        "status": None,
        "summary": None,
        "error": None,
    }
    try:
        response = client.get(url)
        record["status"] = response.status_code
        response.raise_for_status()
        payload = cast("dict[str, Any]", response.json())
        if query.kind == "files":
            record["summary"] = summarise_files(payload)
        elif query.kind == "annotations":
            record["summary"] = summarise_annotations(payload)
        else:
            record["summary"] = {"total": int(payload["total"])}
        if query.kind != "count":
            record["error"] = incomplete_reason(record["summary"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def main(argv: Sequence[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    """Write the report. Returns 0 even when some sources fail; they are listed."""
    parser = argparse.ArgumentParser(description="Survey the bundle source files.")
    parser.add_argument("--out", required=True, type=Path, help="JSON report to write")
    args = parser.parse_args(argv)
    with make_client(transport) as client:
        files = [probe_file(client, source) for source in FILE_SOURCES]
        queries = [run_query(client, query) for query in ENCODE_QUERIES]
    failed = [r["name"] for r in (*files, *queries) if r["error"] is not None]
    report: dict[str, Any] = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
        "queries": queries,
        "failed": failed,
    }
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(files)} files, {len(queries)} queries, {len(failed)} failed")
    for name in failed:
        print(f"  failed: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
