#!/usr/bin/env Rscript
# Parity reference for the deterministic statistical detector Bayesian online change point
# (dfr_onlinebcp). Reads the frozen numeric stream (univariate_stream.csv, column "x"). Uses
# fit() to obtain the per-step numeric outputs (named by R: max_prob, location) and a separate
# update_state() loop to capture the per-step drift boolean. Writes statistical_ref.json.
# Guard: tests/test_quality_statistical.py. See develop/parity.md.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/statistical.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
data <- read.csv(file.path(here, "univariate_stream.csv"), check.names = FALSE)

numeric_columns <- function(ctor) {
  out <- fit(ctor, data)
  as.list(out$drifter_output)
}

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
  list(
    columns = cols,
    drift = drift,
    drifted = any(drift),
    first_drift = if (length(first)) first[1] - 1L else NULL  # 0-based
  )
}

detectors <- list(
  onlinebcp = build(function() dfr_onlinebcp(target_feat = "x"))
)

ref <- list(stream = data$x, n = nrow(data), detectors = detectors)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "statistical_ref.json")
)
cat("wrote statistical_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-9s cols=%s drifted=%s first=%s\n",
              nm, paste(names(d$columns), collapse = ","), d$drifted,
              ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
