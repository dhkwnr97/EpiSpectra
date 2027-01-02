# One fit of susieR::susie_rss, run by epispectra.susie.bridge:
#
#   Rscript --vanilla fit_susie_rss.R <directory>
#
# The directory holds input.json (z, prior_weights, n, L, m, mismatch) and r.bin, the m by m LD
# matrix as little-endian float64. This script writes output.json (V, converged,
# ld_z_lambda, version) and alpha.bin and lbf.bin, both L by m, row by row, as
# little-endian float64. Every argument of susie_rss that is not named here keeps its
# default. Needs the packages susieR and jsonlite.

for (package in c("susieR", "jsonlite")) {
  if (!requireNamespace(package, quietly = TRUE)) {
    stop("the R package ", package, " is not installed: install.packages(\"", package, "\")",
         call. = FALSE)
  }
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("expected one argument, the directory of the exchange")
here <- args[1]

request <- jsonlite::fromJSON(file.path(here, "input.json"))
m <- request$m
values <- readBin(file.path(here, "r.bin"), what = "double", n = m * m, size = 8,
                  endian = "little")
if (length(values) != m * m) stop("r.bin does not hold m * m values")
R <- matrix(values, nrow = m, ncol = m)  # symmetric, so the order of rows and columns is free
rm(values)
z <- as.numeric(request$z)

fit <- susieR::susie_rss(z = z, R = R, n = request$n, L = request$L,
                         prior_weights = as.numeric(request$prior_weights))
if (!identical(dim(fit$alpha), dim(fit$lbf_variable)) || ncol(fit$alpha) != m ||
    nrow(fit$alpha) != request$L || length(fit$V) != request$L) {
  stop("susie_rss returned arrays of another shape than L by m")
}

# A diagnostic only, computed when asked for: without it the fit still stands.
lambda <- NA_real_
if (isTRUE(request$mismatch)) {
  lambda <- tryCatch(
    as.numeric(susieR::estimate_s_rss(z = z, R = R, n = request$n)),
    error = function(e) {
      message("estimate_s_rss failed: ", conditionMessage(e))
      NA_real_
    }
  )
}

writeBin(as.numeric(t(fit$alpha)), file.path(here, "alpha.bin"), size = 8, endian = "little")
writeBin(as.numeric(t(fit$lbf_variable)), file.path(here, "lbf.bin"), size = 8, endian = "little")
output <- list(
  V = I(as.numeric(fit$V)),
  converged = isTRUE(fit$converged),
  ld_z_lambda = if (length(lambda) == 1 && is.finite(lambda)) lambda else NULL,
  version = as.character(utils::packageVersion("susieR"))
)
writeLines(
  jsonlite::toJSON(output, auto_unbox = TRUE, digits = NA, null = "null"),
  file.path(here, "output.json")
)
