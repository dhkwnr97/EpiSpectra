"""Parsers + validators for user-placed raw data files (implemented in M1).

EpiSpectra never auto-downloads. Files arrive under `epispectra_data/raw/...`
by manual user action; this sub-package only reads, validates, and converts
them to Polars / Parquet.
"""
