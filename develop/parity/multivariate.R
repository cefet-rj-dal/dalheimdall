#!/usr/bin/env Rscript
# Parity reference for the deterministic multivariate detector KL-distance (dfr_kldist).
# Reads the frozen multivariate stream (multivariate_stream.csv, columns a,b) and drives the
# detector one ROW at a time through update_state(), capturing the per-step divergence and the
# per-step drift boolean. Writes develop/parity/multivariate_ref.json.
# Guard: tests/test_quality_multivariate.py. See develop/parity.md.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/multivariate.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
data <- read.csv(file.path(here, "multivariate_stream.csv"), check.names = FALSE)

run_row_detector <- function(ctor) {
  out <- list(obj = ctor, drift = FALSE)
  value <- numeric(nrow(data))
  drift <- logical(nrow(data))
  for (i in seq_len(nrow(data))) {
    out <- update_state(out$obj, data[i, , drop = FALSE])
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
  kldist = run_row_detector(dfr_kldist(window_size = 30, breaks = 20))
)

ref <- list(stream = as.list(data), n = nrow(data), detectors = detectors)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "multivariate_ref.json")
)
cat("wrote multivariate_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-7s drifted=%s first_drift(0-based)=%s\n",
              nm, d$drifted, ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
