# fit_fsusie.R — JSON-in / JSON-out wrapper around susieR::susie_rss.
#
# Invoked by epispectra.fsusie.bridge.FSusieBridge.fit via:
#   Rscript --vanilla scripts/fsusie/fit_fsusie.R --input <in.json> --output <out.json>
#
# Input JSON schema (see docstring in src/epispectra/fsusie/bridge.py):
#   { variant_ids, z_scores, ld_matrix, n_ref, L_SuSiE, alpha_fsusie, kappa }
#
# Output JSON schema (matches src/epispectra/fsusie/schema.py::FSusieResult):
#   { variant_ids, pip, cs_id, cs_size, theta_hat, alpha_fsusie, L_SuSiE,
#     ld_panel, n_ref, kappa, fallback_used }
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

variant_ids  <- as.character(payload$variant_ids)
z_scores     <- as.numeric(payload$z_scores)
ld_matrix    <- as.matrix(payload$ld_matrix)
n_ref        <- as.integer(payload$n_ref)
L_SuSiE      <- as.integer(payload$L_SuSiE)
alpha_fsusie <- as.numeric(payload$alpha_fsusie)
kappa        <- as.numeric(payload$kappa)

# Sanity: shapes
stopifnot(length(z_scores) == length(variant_ids))
stopifnot(nrow(ld_matrix) == length(z_scores))
stopifnot(nrow(ld_matrix) == ncol(ld_matrix))

# Fit SuSiE-RSS.
# Reference: Context7 /stephenslab/susier — susie_rss(z, R, L, ...).
fit <- tryCatch(
  susie_rss(z = z_scores, R = ld_matrix, n = n_ref, L = L_SuSiE),
  error = function(e) {
    msg <- conditionMessage(e)
    cat("susie_rss error:", msg, "\n", file = stderr())
    NULL
  }
)

if (is.null(fit)) {
  # Emit a graceful empty-CS result so the bridge can surface the failure as
  # an FSusieResult with fallback_used set.
  out <- list(
    variant_ids = variant_ids,
    pip = rep(0.0, length(variant_ids)),
    cs_id = rep(-1L, length(variant_ids)),
    cs_size = 0L,
    theta_hat = rep(0.0, 5),
    alpha_fsusie = alpha_fsusie,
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
cs  <- susie_get_cs(fit, Xcorr = ld_matrix, coverage = alpha_fsusie, min_abs_corr = 0.5)

# Build cs_id vector: -1 if variant is not in any CS, else 1-indexed CS number.
n_vars <- length(variant_ids)
cs_id <- rep(-1L, n_vars)
n_cs <- 0L
if (!is.null(cs$cs) && length(cs$cs) > 0) {
  for (i in seq_along(cs$cs)) {
    members <- cs$cs[[i]]
    if (length(members) > 0) {
      cs_id[members] <- i
      n_cs <- n_cs + 1L
    }
  }
}

# Per-scale scalar effects: collapse fit$mu (L_SuSiE × p) into 5 scale buckets by
# uniform partition of variant indices. This is a placeholder for the wavelet-
# domain scale projection the full fSuSiE paper does; until the wavelet step is
# wired in (deferred to a fSuSiE-proper integration in M2 extensions), this
# 5-bucket summary keeps the output schema stable.
theta_hat <- rep(0.0, 5)
if (!is.null(fit$mu) && is.matrix(fit$mu) && nrow(fit$mu) > 0) {
  # Aggregate posterior means across L_SuSiE single effects, then bucket by
  # variant index quintile.
  agg <- colMeans(fit$mu)
  bucket_size <- ceiling(length(agg) / 5)
  for (b in seq_len(5)) {
    lo <- (b - 1L) * bucket_size + 1L
    hi <- min(b * bucket_size, length(agg))
    if (lo <= hi) {
      theta_hat[b] <- mean(agg[lo:hi])
    }
  }
}

out <- list(
  variant_ids = variant_ids,
  pip = as.numeric(pip),
  cs_id = as.integer(cs_id),
  cs_size = n_cs,
  theta_hat = as.numeric(theta_hat),
  alpha_fsusie = alpha_fsusie,
  L_SuSiE = L_SuSiE,
  ld_panel = "unknown",   # caller sets this on the Python side
  n_ref = n_ref,
  kappa = kappa,
  fallback_used = NA
)

write(toJSON(out, auto_unbox = TRUE, digits = NA, na = "null"), output_path)
