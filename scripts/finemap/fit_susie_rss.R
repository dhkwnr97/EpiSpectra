# fit_susie_rss.R — JSON-in / JSON-out wrapper around susieR::susie_rss.
#
# v0.3.1: renamed from fit_fsusie.R. The math was already SuSiE-RSS; only the
# misleading "fSuSiE" naming is fixed, the `theta_hat` wavelet-scale buckets
# (which were a v0.2 placeholder) are removed (GPW now does the wavelet work,
# pure-Python), and `posterior_beta` is added to the output so GPW (L1b) can
# read the locus-wide β̂ vector and apply the db4 DWT to it.
#
# Invoked by epispectra.finemap.bridge.SusieRssBridge.fit via:
#   Rscript --vanilla scripts/finemap/fit_susie_rss.R --input <in.json> --output <out.json>
#
# Input JSON schema (see docstring in src/epispectra/finemap/bridge.py):
#   { variant_ids, z_scores, ld_matrix, n_ref, L_SuSiE, coverage, kappa }
#
# Output JSON schema (matches src/epispectra/finemap/schema.py::FineMapResult):
#   { variant_ids, pip, posterior_beta, cs_id, cs_size, n_credible_sets,
#     coverage, L_SuSiE, ld_panel, n_ref, kappa, fallback_used }
#
# Requires: susieR (>= 0.12.35), jsonlite.

suppressPackageStartupMessages({
  library(jsonlite)
  library(susieR)
})

argv <- commandArgs(trailingOnly = TRUE)

# Tiny arg parser: --input PATH --output PATH
get_arg <- function(name) {
  i <- match(name, argv)
  if (is.na(i) || i + 1 > length(argv)) {
    stop(sprintf("missing required argument: %s", name))
  }
  argv[i + 1]
}

input_path  <- get_arg("--input")
output_path <- get_arg("--output")

payload <- fromJSON(input_path, simplifyVector = TRUE)

variant_ids <- as.character(payload$variant_ids)
z_scores    <- as.numeric(payload$z_scores)
ld_matrix   <- as.matrix(payload$ld_matrix)
n_ref       <- as.integer(payload$n_ref)
L_SuSiE     <- as.integer(payload$L_SuSiE)
coverage    <- as.numeric(payload$coverage)
kappa       <- as.numeric(payload$kappa)

# Sanity: shapes
stopifnot(length(z_scores) == length(variant_ids))
stopifnot(nrow(ld_matrix) == length(z_scores))
stopifnot(nrow(ld_matrix) == ncol(ld_matrix))

# Fit SuSiE-RSS.
# Reference: Context7 /stephenslab/susier — susie_rss(z, R, n, L, coverage, ...).
fit <- tryCatch(
  susie_rss(
    z = z_scores,
    R = ld_matrix,
    n = n_ref,
    L = L_SuSiE,
    coverage = coverage
  ),
  error = function(e) {
    msg <- conditionMessage(e)
    cat("susie_rss error:", msg, "\n", file = stderr())
    NULL
  }
)

if (is.null(fit)) {
  # Emit a graceful zero-signal result so the bridge can surface the failure
  # as a FineMapResult with fallback_used set.
  out <- list(
    variant_ids = variant_ids,
    pip = rep(0.0, length(variant_ids)),
    posterior_beta = rep(0.0, length(variant_ids)),
    cs_id = rep(-1L, length(variant_ids)),
    cs_size = rep(0L, length(variant_ids)),
    n_credible_sets = 0L,
    coverage = coverage,
    L_SuSiE = L_SuSiE,
    ld_panel = "unknown",
    n_ref = n_ref,
    kappa = kappa,
    fallback_used = "susie_rss_failed"
  )
  write(toJSON(out, auto_unbox = TRUE, digits = NA), output_path)
  quit(status = 0)
}

# Extract PIPs (per-variant) and credible sets.
pip <- susie_get_pip(fit)
cs  <- tryCatch(
  susie_get_cs(fit, Xcorr = ld_matrix, coverage = coverage, min_abs_corr = 0.5),
  error = function(e) {
    msg <- conditionMessage(e)
    cat("susie_get_cs error:", msg, "\n", file = stderr())
    NULL
  }
)

# Posterior mean effect β̂ per variant: aggregate over the L_SuSiE single
# effects. Per susie-rss output object: fit$alpha is the (L × P) posterior
# inclusion matrix and fit$mu is the (L × P) posterior mean per component,
# so β̂_p = Σ_l α_{l,p} · μ_{l,p}.
posterior_beta <- rep(0.0, length(variant_ids))
if (!is.null(fit$alpha) && !is.null(fit$mu) && is.matrix(fit$alpha) && is.matrix(fit$mu)) {
  if (ncol(fit$alpha) == length(variant_ids) && all(dim(fit$alpha) == dim(fit$mu))) {
    posterior_beta <- as.numeric(colSums(fit$alpha * fit$mu))
  }
}

# Per-variant credible-set annotations.
n_vars <- length(variant_ids)
cs_id <- rep(-1L, n_vars)
cs_size_per_variant <- rep(0L, n_vars)
n_cs <- 0L

if (!is.null(cs) && !is.null(cs$cs) && length(cs$cs) > 0) {
  for (i in seq_along(cs$cs)) {
    members <- as.integer(cs$cs[[i]])
    members <- members[members >= 1L & members <= n_vars]

    if (length(members) > 0) {
      cs_id[members] <- i
      cs_size_per_variant[members] <- length(members)
      n_cs <- n_cs + 1L
    }
  }
}

out <- list(
  variant_ids = variant_ids,
  pip = as.numeric(pip),
  posterior_beta = as.numeric(posterior_beta),
  cs_id = as.integer(cs_id),
  cs_size = as.integer(cs_size_per_variant),
  n_credible_sets = as.integer(n_cs),
  coverage = coverage,
  L_SuSiE = L_SuSiE,
  ld_panel = "unknown",   # caller sets this on the Python side
  n_ref = n_ref,
  kappa = kappa,
  fallback_used = NA
)

write(toJSON(out, auto_unbox = TRUE, digits = NA, na = "null"), output_path)
