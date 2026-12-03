#!/usr/bin/env Rscript
# Parity reference for the window hypothesis-test detectors LBDD (Levene) and MCDD (Shapiro).
# Reads the frozen numeric stream (univariate_stream.csv, column "x"). Uses fit() for the per-step
# numeric columns and an update_state() loop for the per-step drift boolean.
# Writes develop/parity/backend_ref.json. Guard: tests/test_quality_backend.py.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/backend.R
#
# LBDD turns out to be EXACT (R vs scipy Levene agree to ~1e-15; decision identical). MCDD is
# BACKEND: the Shapiro p-values agree, but the two-sample comparison p-value (and thus the
# decision) diverges from scipy near the threshold -- the guard locks the Shapiro columns and
# characterizes the comparison divergence instead of asserting an exact MCDD decision.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
data <- read.csv(file.path(here, "univariate_stream.csv"), check.names = FALSE)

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
  lbdd = build(function() dfr_lbdd(target_feat = "x", window_size = 30)),
  mcdd = build(function() dfr_mcdd(target_feat = "x", window_size = 30))
)

ref <- list(stream = data$x, n = nrow(data), detectors = detectors)
writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "backend_ref.json")
)
cat("wrote backend_ref.json\n")
for (nm in names(detectors)) {
  d <- detectors[[nm]]
  cat(sprintf("  %-4s cols=%s drifted=%s first=%s\n",
              nm, paste(names(d$columns), collapse = ","), d$drifted,
              ifelse(is.null(d$first_drift), "none", d$first_drift)))
}
