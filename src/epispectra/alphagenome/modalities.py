from __future__ import annotations

CANONICAL_AG_MODALITIES: tuple[str, ...] = (
    "rna_seq",
    "atac",
    "chip_histone",
    "contact_maps",
)

AG_MODALITY_TO_METADATA_ATTR: dict[str, str] = {
    "rna_seq": "rna_seq",
    "atac": "atac",
    "chip_histone": "chip_histone",
    "contact_maps": "contact_maps",
}

LOG2_DELTA_MODALITIES: frozenset[str] = frozenset(
    {"rna_seq", "atac", "chip_histone"}
)

RAW_DELTA_MODALITIES: frozenset[str] = frozenset(
    {"contact_maps"}
)


def validate_modality(modality: str) -> str:
    """Return canonical AlphaGenome modality name or raise."""
    m = modality.strip()
    if m not in CANONICAL_AG_MODALITIES:
        raise ValueError(
            f"unknown AlphaGenome modality {modality!r}; "
            f"expected one of {CANONICAL_AG_MODALITIES}"
        )
    return m


def validate_modalities(modalities: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Validate and de-duplicate modalities while preserving order."""
    out: list[str] = []
    seen: set[str] = set()

    for modality in modalities:
        m = validate_modality(modality)
        if m not in seen:
            out.append(m)
            seen.add(m)

    return tuple(out)