#!/usr/bin/env Rscript
# Parity reference for ensemble, PROTON OOD, and streaming detection (closing Phase E):
#   - dfr_proton (on frozen proton_stream.csv: 120 rows, 3D embeddings + 2 class probs)
#   - dfr_crisp (OR combination of dfr_ddm + dfr_ecdd on error_stream.csv)
#   - dfr_fedd (majority voting of dfr_ddm + dfr_ecdd on error_stream.csv)
#   - stream_detection (with dfr_page_hinkley on univariate_stream.csv)
# Writes proton_stream.csv (if absent) and ensemble_proton_ref.json.
# Guard: tests/test_quality_ensemble_proton.py.
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/ensemble_proton.R
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/heimdall", quiet = TRUE)
  library(jsonlite)
}))

here <- "c:/Git/dal/dalheimdall/develop/parity"
proton_csv <- file.path(here, "proton_stream.csv")
if (!file.exists(proton_csv)) {
  set.seed(1)
  make_rows <- function(n, center, p1) {
    e <- sweep(matrix(stats::rnorm(3 * n, sd = 0.05), n), 2, center, "+")
    data.frame(e1 = e[, 1], e2 = e[, 2], e3 = e[, 3], p1 = p1, p2 = 1 - p1)
  }
  pstream <- rbind(
    make_rows(50, c(1, 0, 0), 0.9),
    make_rows(50, c(0, 1, 0), 0.1),
    make_rows(20, c(0, 0, 1), 0.9)
  )
  write.csv(pstream, proton_csv, row.names = FALSE)
}
proton_df <- read.csv(proton_csv, check.names = FALSE)
err_df <- read.csv(file.path(here, "error_stream.csv"), check.names = FALSE)
uni_df <- read.csv(file.path(here, "univariate_stream.csv"), check.names = FALSE)

# 1. PROTON
p_model <- fit(
  dfr_proton(
    embedding_cols = c("e1", "e2", "e3"),
    prob_cols = c("p1", "p2"),
    threshold = -0.5
  ),
  proton_df
)
p_out <- p_model$drifter_output
p_step <- list(
  obj = dfr_proton(
    embedding_cols = c("e1", "e2", "e3"),
    prob_cols = c("p1", "p2"),
    threshold = -0.5
  ),
  drift = FALSE
)
p_drift <- logical(nrow(proton_df))
for (i in seq_len(nrow(proton_df))) {
  p_step <- update_state(p_step$obj, proton_df[i, , drop = FALSE])
  p_drift[i] <- isTRUE(p_step$drift)
}
p_first <- which(p_drift)

# 2. Crisp & FEDD ensembles on univariate_stream.csv (dist_based members)
run_uni_ens <- function(ctor_fun) {
  out <- list(obj = ctor_fun(), drift = FALSE)
  drift <- logical(nrow(uni_df))
  for (i in seq_len(nrow(uni_df))) {
    out <- update_state(out$obj, uni_df[i, , drop = FALSE])
    drift[i] <- isTRUE(out$drift)
  }
  first <- which(drift)
  list(
    drift = drift,
    drifted = any(drift),
    first_drift = if (length(first)) first[1] - 1L else NULL
  )
}

crisp_res <- run_uni_ens(function() dfr_crisp(
  list(dfr_adwin(target_feat = "x"), dfr_page_hinkley(target_feat = "x")),
  combination = "or"
))
fedd_res <- run_uni_ens(function() dfr_fedd(
  list(dfr_adwin(target_feat = "x"), dfr_page_hinkley(target_feat = "x")),
  voting = "majority"
))

# 3. StreamDetection with Page-Hinkley on univariate_stream.csv
sd_sim <- fit(stream_detection(dfr_page_hinkley(target_feat = "x")), uni_df)
sd_ev <- sd_sim$events
sd_idx <- as.integer(sd_ev$idx[sd_ev$type == "drift"]) - 1L  # 0-based

ref <- list(
  proton = list(
    n = nrow(proton_df),
    score = as.numeric(p_out$score),
    base_score = as.numeric(p_out$base_score),
    proto_score = as.numeric(p_out$proto_score),
    alpha = as.numeric(p_out$alpha),
    variance = as.numeric(p_out$variance),
    drift = p_drift,
    drifted = any(p_drift),
    first_drift = if (length(p_first)) p_first[1] - 1L else NULL
  ),
  crisp = crisp_res,
  fedd = fedd_res,
  stream_detection_ph = list(
    drift_indices = sd_idx
  )
)

writeLines(
  toJSON(ref, digits = NA, auto_unbox = TRUE, null = "null", na = "null"),
  file.path(here, "ensemble_proton_ref.json")
)
cat("wrote ensemble_proton_ref.json\n")
cat(sprintf("  proton   drifted=%s first=%s\n", ref$proton$drifted, ref$proton$first_drift))
cat(sprintf("  crisp    drifted=%s first=%s\n", crisp_res$drifted, crisp_res$first_drift))
cat(sprintf("  fedd     drifted=%s first=%s\n", fedd_res$drifted, fedd_res$first_drift))
cat(sprintf("  stream_detection_ph indices=%s\n", paste(sd_idx, collapse = ",")))
