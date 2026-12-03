#!/usr/bin/env Rscript
# Parity reference for the deterministic structural detector DDE feature-drift (dfr_dde, js test).
# Reads the frozen multivariate stream (multivariate_stream.csv, columns a,b). Uses fit() to get
# the per-step "drifting" count and an update_state() loop for the per-step drift boolean.
# Writes develop/parity/structural_ref.json. Guard: tests/test_quality_structural.py.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/structural.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
data <- read.csv(file.path(here, "multivariate_stream.csv"), check.names = FALSE)

SEED <- 42L

numeric_columns <- function(ctor) as.list(fit(ctor, data)$drifter_output)

drift_vector <- function(ctor) {
  out <- list(obj = ctor, drift = FALSE)
  drift <- logical(nrow(data))
  for (i in seq_len(nrow(data))) {
    out <- update_state(out$obj, data[i, , drop = FALSE])
    drift[i] <- isTRUE(out$drift)
  }
  drift
}

build <- function(ctor_fun) {
  cols <- numeric_columns(ctor_fun())
  drift <- drift_vector(ctor_fun())
  first <- which(drift)
  list(columns = cols, drift = drift, drifted = any(drift),
       first_drift = if (length(first)) first[1] - 1L else NULL)
}

detectors <- list(
  dde = build(function() dfr_dde(target_feat = c("a", "b"), window_size = 30, seed = SEED))
)

ref <- list(stream = as.list(data), n = nrow(data), seed = SEED, detectors = detectors)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "structural_ref.json")
)
cat("wrote structural_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-3s cols=%s drifted=%s first=%s\n",
              nm, paste(names(d$columns), collapse = ","), d$drifted,
              ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
