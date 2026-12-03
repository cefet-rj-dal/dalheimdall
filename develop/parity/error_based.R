#!/usr/bin/env Rscript
# Parity reference for the classic error-based drift detectors (DDM / EDDM / HDDM).
# Reads the frozen 0/1 error stream (error_stream.csv) and drives each detector one
# observation at a time through update_state(), collecting BOTH the per-step numeric
# drifter output and the per-step drift boolean (fit() only keeps the numeric column,
# so the drift vector is reconstructed here). Writes develop/parity/error_based_ref.json.
# Guard: tests/test_quality_error_based.py. See develop/parity.md.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/error_based.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
stream <- read.csv(file.path(here, "error_stream.csv"))$error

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
  ddm   = run_detector(dfr_ddm(min_instances = 15)),
  eddm  = run_detector(dfr_eddm(min_instances = 15)),
  hddm  = run_detector(dfr_hddm()),
  ecdd  = run_detector(dfr_ecdd()),
  cusum = run_detector(dfr_cusum())
)

ref <- list(
  stream = stream,
  n = length(stream),
  detectors = detectors
)

writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "error_based_ref.json")
)
cat("wrote error_based_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-5s drifted=%s first_drift(0-based)=%s\n",
              nm, d$drifted, ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
