#!/usr/bin/env Rscript
# Parity reference for the extended deterministic/stochastic detectors closing Phase E:
#   - dfr_fastlr (error-based, on error_stream.csv)
#   - dfr_greedyks, dfr_qts, dfr_psi, dfr_cosine, dfr_kswin (on univariate_stream.csv)
# Writes extended_detectors_ref.json. Guard: tests/test_quality_extended_detectors.py.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/extended_detectors.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
err_df <- read.csv(file.path(here, "error_stream.csv"), check.names = FALSE)
uni_df <- read.csv(file.path(here, "univariate_stream.csv"), check.names = FALSE)

build_error <- function(ctor_fun) {
  y <- as.numeric(err_df$error)
  out_fit <- fit(ctor_fun(), y)
  cols <- as.list(out_fit$drifter_output)
  out <- list(obj = ctor_fun(), drift = FALSE)
  drift <- logical(length(y))
  for (i in seq_along(y)) {
    out <- update_state(out$obj, y[i])
    drift[i] <- isTRUE(out$drift)
  }
  first <- which(drift)
  list(
    columns = cols,
    drift = drift,
    drifted = any(drift),
    first_drift = if (length(first)) first[1] - 1L else NULL
  )
}

build_uni <- function(ctor_fun) {
  out_fit <- fit(ctor_fun(), uni_df)
  cols <- as.list(out_fit$drifter_output)
  out <- list(obj = ctor_fun(), drift = FALSE)
  drift <- logical(nrow(uni_df))
  for (i in seq_len(nrow(uni_df))) {
    out <- update_state(out$obj, uni_df[i, , drop = FALSE])
    drift[i] <- isTRUE(out$drift)
  }
  first <- which(drift)
  list(
    columns = cols,
    drift = drift,
    drifted = any(drift),
    first_drift = if (length(first)) first[1] - 1L else NULL
  )
}

detectors <- list(
  fastlr = build_error(function() dfr_fastlr(tau = 5, eps = 0)),
  greedyks = build_uni(function() dfr_greedyks(
    cdf = "norm", m = 30, alpha = 0.01, grace_period = 30,
    reference_size = 50, target_feat = "x"
  )),
  qts = build_uni(function() dfr_qts(
    target_feat = "x", height = 4, window_size = 30, reference_size = 50
  )),
  psi = build_uni(function() dfr_psi(
    target_feat = "x", n_reference = 50, window_size = 30, bins = 10, threshold = 0.25
  )),
  cosine = build_uni(function() dfr_cosine(
    target_feat = "x", n_reference = 50, window_size = 30, threshold = 0.5
  )),
  kswin = build_uni(function() dfr_kswin(
    target_feat = "x", window_size = 40, stat_size = 15, alpha = 0.005, seed = 42
  ))
)

ref <- list(
  error_stream = as.numeric(err_df$error),
  univariate_stream = as.numeric(uni_df$x),
  detectors = detectors
)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "extended_detectors_ref.json")
)
cat("wrote extended_detectors_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-10s cols=%s drifted=%s first=%s\n",
              nm, paste(names(d$columns), collapse = ","), d$drifted,
              ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
