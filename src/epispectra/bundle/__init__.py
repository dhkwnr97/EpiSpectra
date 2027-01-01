"""The precomputed annotation bundle: its manifest, verification and reader."""

from epispectra.bundle.manifest import SUPPORTED_BUNDLE_MAJOR, BundleError, verify_bundle
from epispectra.bundle.reader import Bundle

__all__ = ["SUPPORTED_BUNDLE_MAJOR", "Bundle", "BundleError", "verify_bundle"]
