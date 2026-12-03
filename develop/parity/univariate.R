#!/usr/bin/env Rscript
# Parity reference for the deterministic univariate-window detectors (ADWIN / PageHinkley).
# Reads the frozen numeric stream (univariate_stream.csv, column "x") and drives each detector
# one observation at a time through update_state(), capturing the per-step numeric output and
# the per-step drift boolean. Writes develop/parity/univariate_ref.json.
# Guard: tests/test_quality_univariate.py. See develop/parity.md.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/univariate.R
#
# NOTE: LBDD (Levene p) and MCDD (Shapiro p) are deferred to the rollout -- their p-values come
# from R vs scipy backends and are benign-numeric, not exact; KSWIN draws a random window sample
# (stochastic). Only the pure-arithmetic detectors are locked here as exact.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
stream <- read.csv(file.path(here, "univariate_stream.csv"))$x

run_detector <- function(ctor) {
  out <- list(obj = ctor, drift = FALSE)
  value <- numeric(length(stream))
  drift <- logical(length(stream))
  for (i in seq_along(stream)) {
    out <- update_state(out$obj, stream[i])
    lo <- out$obj$last_drifter_output
    value[i] <- if (is.null(lo) || length(lo) == 0) NA_real_ else as.numeric(lo)[1]
    drift[i] <- isTRUE(out$drift)
  }
  first <- which(drift)
  list(
    value = value,
    drift = drift,
    drifted = any(drift),
    first_drift = if (length(first)) first[1] - 1L else NULL  # 0-based, to match Python
  )
}

detectors <- list(
  adwin        = run_detector(dfr_adwin()),
  page_hinkley = run_detector(dfr_page_hinkley())
)

ref <- list(stream = stream, n = length(stream), detectors = detectors)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "univariate_ref.json")
)
cat("wrote univariate_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-13s drifted=%s first_drift(0-based)=%s\n",
              nm, d$drifted, ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
