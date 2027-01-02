"""The fixtures of the offline runs, for the stage tests here."""

from tests.integration.conftest import (
    fake_cfg,
    genome_path,
    offline_cfg,
    offline_cfg_null,
    with_fake,
)
from tests.m2.test_live_fill import key_and_service

__all__ = [
    "fake_cfg",
    "genome_path",
    "key_and_service",
    "offline_cfg",
    "offline_cfg_null",
    "with_fake",
]
