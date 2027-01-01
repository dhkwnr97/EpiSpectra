"""L1a Disease Genetic Evidence — SuSiE-RSS fine-mapping bridge (M2, v0.3.1).

Wraps R's susieR::susie_rss via a JSON-IPC subprocess. Returns per-variant
posterior inclusion probabilities (PIP), credible-set membership, and the
posterior mean effect vector β̂. The β̂ vector is consumed downstream by
the GPW lens (`epispectra.research.wavelet.gpw`) to compute statistical-signal
wavelet features per `docs/v3_02 §2.2`.

Authoritative defaults per `docs/v3_04 §2`:
    L_SuSiE = 10, coverage (α) = 0.95, ancestry-matched LD panel.
"""
