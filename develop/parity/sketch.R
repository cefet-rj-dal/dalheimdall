#!/usr/bin/env Rscript
# Parity reference for the incremental Kolmogorov-Smirnov detector (dfr_iks).
# IKS breaks ties with a seeded LCG (48271 * seed %% 2147483647); with the SAME fixed seed on
# both sides the KS statistic D and the drift decision are reproducible, so the verdict is
# exact-under-seed. Reads the frozen numeric stream (univariate_stream.csv, column "x"), drives
# the detector one ROW at a time through update_state(), capturing the per-step D and drift
# boolean. Writes develop/parity/sketch_ref.json. Guard: tests/test_quality_sketch.py.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/sketch.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
data <- read.csv(file.path(here, "univariate_stream.csv"), check.names = FALSE)

SEED <- 42L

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
  iks = run_row_detector(dfr_iks(target_feat = "x", window_size = 40, seed = SEED))
)

ref <- list(stream = data$x, n = nrow(data), seed = SEED, detectors = detectors)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "sketch_ref.json")
)
cat("wrote sketch_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-4s drifted=%s first_drift(0-based)=%s\n",
              nm, d$drifted, ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
