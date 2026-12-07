# Load pydaltoolbox, dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the synthetic streams and define the features, the target and the simulation parameters.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
target = "target"

# Model threshold
th = 0.5

# Simulation parameters
batch_size = 50
warmup_size = batch_size * 2

# Load the stream with a mean shift and force the target as a factor.
df = st_drift_examples["mv_vct_real_drift"].copy()
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())

# Plot the features, coloured by the target.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.show()

# Instantiate the FEDD detector.
# Combine an LBDD on each feature with a multivariate KLDIST. A drift is reported when the
# fuzzy votes of a majority of the members, spread over 30 observations, agree.
drifter = ph.dfr_fedd(
    {
        "lbdd_serie1": ph.dfr_lbdd(target_feat="serie1", window_size=40, alpha=0.01),
        "lbdd_serie2": ph.dfr_lbdd(target_feat="serie2", window_size=40, alpha=0.01),
        "kldist": ph.dfr_kldist(window_size=100, threshold=0.1, breaks=10),
    },
    voting="majority",
    tolerance=30,
)

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaKnn(target, slevels, k=1),  # 1-nearest-neighbour classifier (same predictions in R and Python)
    drift_method=drifter,  # Using FEDD
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),  # Normalization with MinMax
    warmup_size=warmup_size,  # Warmup size used to train models
    incremental_memory=False,  # Do not force retrain in each batch
    class_balance="inactive",  # No class balancing
    target_uni_drifter=False,  # Uses each features individually
    active_warmup=False,  # Only trains when warmup_size rows are available
    verbose=True,  # Shows status messages
)

# Simulation
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])

# Print the results of each batch and the batches where a drift was reported.
print(results)

# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")

# Show the detected drifts over each feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.axvline(250, color="blue", linestyle="--")
    for drift_index in sim.drifts:
        plt.axvline(drift_index * batch_size, color="red", linestyle=":")
    plt.show()

# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")

# Plot the classification performance over time (accuracy of each batch). Grey areas are
# batches with missing predictions; dotted red lines mark the detected drifts (retraining).
plt.figure(figsize=(8, 4))
plt.plot(results["batch"] * batch_size, results["accuracy"], color="black", marker="o")
for b in results.loc[missing > 0, "batch"]:
    plt.axvspan((b - 1) * batch_size, b * batch_size, color="grey", alpha=0.3, linewidth=0)
plt.title(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
plt.xlabel("Observation")
plt.ylabel("Batch accuracy")
plt.ylim(0, 1.05)
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle=":")
plt.show()

# Load the stream with a variance shift and force the target as a factor.
df = st_drift_examples["mv_vdp_real_drift"].copy()
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())

# Plot the features, coloured by the target.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.show()

# Instantiate the FEDD detector.
# Combine an LBDD on each feature with a multivariate KLDIST. A drift is reported when the
# fuzzy votes of a majority of the members, spread over 30 observations, agree.
drifter = ph.dfr_fedd(
    {
        "lbdd_serie1": ph.dfr_lbdd(target_feat="serie1", window_size=40, alpha=0.01),
        "lbdd_serie2": ph.dfr_lbdd(target_feat="serie2", window_size=40, alpha=0.01),
        "kldist": ph.dfr_kldist(window_size=100, threshold=0.1, breaks=10),
    },
    voting="majority",
    tolerance=30,
)

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaKnn(target, slevels, k=1),  # 1-nearest-neighbour classifier (same predictions in R and Python)
    drift_method=drifter,  # Using FEDD
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),  # Normalization with MinMax
    warmup_size=warmup_size,  # Warmup size used to train models
    incremental_memory=False,  # Do not force retrain in each batch
    class_balance="inactive",  # No class balancing
    target_uni_drifter=False,  # Uses each features individually
    active_warmup=False,  # Only trains when warmup_size rows are available
    verbose=True,  # Shows status messages
)

# Simulation
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])

# Print the results of each batch and the batches where a drift was reported.
print(results)

# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")

# Show the detected drifts over each feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.axvline(250, color="blue", linestyle="--")
    for drift_index in sim.drifts:
        plt.axvline(drift_index * batch_size, color="red", linestyle=":")
    plt.show()

# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")

# Plot the classification performance over time (accuracy of each batch). Grey areas are
# batches with missing predictions; dotted red lines mark the detected drifts (retraining).
plt.figure(figsize=(8, 4))
plt.plot(results["batch"] * batch_size, results["accuracy"], color="black", marker="o")
for b in results.loc[missing > 0, "batch"]:
    plt.axvspan((b - 1) * batch_size, b * batch_size, color="grey", alpha=0.3, linewidth=0)
plt.title(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
plt.xlabel("Observation")
plt.ylabel("Batch accuracy")
plt.ylim(0, 1.05)
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle=":")
plt.show()

print(f"Successfull run at {datetime.now()}")
