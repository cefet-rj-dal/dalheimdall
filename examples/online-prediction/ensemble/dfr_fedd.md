# Fuzzy Ensemble Drift Detector (FEDD) Example

`DfrFedd` runs several distribution-based detectors in parallel and combines their alarms by voting. With `tolerance > 1`, each alarm gives a triangular fuzzy vote that decays over `tolerance` observations (FEDD), so members that fire at nearby, but not identical, positions can reinforce each other. With `tolerance <= 1`, only simultaneous alarms count (crisp voting, CEDD). The voting rule can be `"majority"`, `"efer"` or `"threshold"`. Because the members are unsupervised distribution-based detectors, the ensemble detects **virtual concept drift**. Wrapped in `AdpRetrain`, each drift discards the old training data and the classifier is retrained on the new concept.

**Reference:** Giusti Tavares, L., Lima, J., Melo, M., Chen, C., Garibaldi, J., Scatena, G. S., Costa, A. H. R., Gomi, E. S., Salles, R., Pacitti, E., Santos, I., Siqueira, I. G., Carvalho, D., Coutinho, R., Porto, F., and Ogasawara, E. (2025). *Fuzzy-based ensemble method for robust concept drift detection in multivariate time series*. International Joint Conference on Neural Networks (IJCNN). <doi:10.1109/IJCNN64981.2025.11228919>

## Learning goal

This example is a compact template for online prediction with ensemble drift monitoring. FEDD is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`). The ensemble combines three members: a Levene-based detector (LBDD) on each feature and the multivariate KLDIST detector. The majority vote filters out the isolated false alarms of a single member.


```
# Load pydaltoolbox, dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the synthetic streams and define the features, the target and the simulation parameters.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
target = "target"

# Model threshold
th = 0.5

# Simulation parameters
batch_size = 50
warmup_size = batch_size * 2
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift and force the target as a factor.
df = st_drift_examples["mv_vct_real_drift"].copy()
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```


```
# Plot the features, coloured by the target.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_fedd/output_6_0.png)
    



    
![png](fig/dfr_fedd/output_6_1.png)
    



```
# Instantiate the FEDD detector.
# Combine an LBDD on each feature with a multivariate KLDIST. A drift is reported when the
# fuzzy votes of a majority of the members, spread over 30 observations, agree.
drifter = ph.DfrFedd(
    {
        "lbdd_serie1": ph.DfrLbdd(target_feat="serie1", window_size=40, alpha=0.01),
        "lbdd_serie2": ph.DfrLbdd(target_feat="serie2", window_size=40, alpha=0.01),
        "kldist": ph.DfrKldist(window_size=100, threshold=0.1, breaks=10),
    },
    voting="majority",
    tolerance=30,
)

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=drifter,  # Using FEDD
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),  # Normalization with MinMax
    warmup_size=warmup_size,  # Warmup size used to train models
    incremental_memory=False,  # Do not force retrain in each batch
    class_balance="inactive",  # No class balancing
    target_uni_drifter=False,  # Uses each features individually
    active_warmup=False,  # Only trains when warmup_size rows are available
    verbose=True,  # Shows status messages
)
```


```
# Simulation
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])
```

    AdpRetrain detected a drift, discarding old data



```
# Print the results of each batch and the batches where a drift was reported.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  28   3  19   0    False      0.94   0.903226  1.000000  0.949153
    3      4  27   3  20   0    False      0.94   0.900000  1.000000  0.947368
    4      5  21   4  25   0    False      0.92   0.840000  1.000000  0.913043
    5      6  25  25   0   0     True      0.50   0.500000  1.000000  0.666667
    6      7   0   0   0   0    False       NaN        NaN       NaN       NaN
    7      8  24   0  23   3    False      0.94   1.000000  0.888889  0.941176
    8      9  21   0  23   6    False      0.88   1.000000  0.777778  0.875000
    9     10  18   1  26   5    False      0.88   0.947368  0.782609  0.857143



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.82 Recall 0.9213483146067416 F1 0.8677248677248677 Accuracy 0.8571428571428571



```
# Show the detected drifts over each feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.axvline(250, color="blue", linestyle="--")
    for drift_index in sim.drifts:
        plt.axvline(drift_index * batch_size, color="red", linestyle=":")
    plt.show()
```


    
![png](fig/dfr_fedd/output_11_0.png)
    



    
![png](fig/dfr_fedd/output_11_1.png)
    



```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 150 of 500 (30%)



```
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
```


    
![png](fig/dfr_fedd/output_13_0.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift and force the target as a factor.
df = st_drift_examples["mv_vdp_real_drift"].copy()
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())
```


```
# Plot the features, coloured by the target.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_fedd/output_16_0.png)
    



    
![png](fig/dfr_fedd/output_16_1.png)
    



```
# Instantiate the FEDD detector.
# Combine an LBDD on each feature with a multivariate KLDIST. A drift is reported when the
# fuzzy votes of a majority of the members, spread over 30 observations, agree.
drifter = ph.DfrFedd(
    {
        "lbdd_serie1": ph.DfrLbdd(target_feat="serie1", window_size=40, alpha=0.01),
        "lbdd_serie2": ph.DfrLbdd(target_feat="serie2", window_size=40, alpha=0.01),
        "kldist": ph.DfrKldist(window_size=100, threshold=0.1, breaks=10),
    },
    voting="majority",
    tolerance=30,
)

# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=drifter,  # Using FEDD
    norm_class=ph.NrmMemory(norm_class=dal.MinMax()),  # Normalization with MinMax
    warmup_size=warmup_size,  # Warmup size used to train models
    incremental_memory=False,  # Do not force retrain in each batch
    class_balance="inactive",  # No class balancing
    target_uni_drifter=False,  # Uses each features individually
    active_warmup=False,  # Only trains when warmup_size rows are available
    verbose=True,  # Shows status messages
)
```


```
# Simulation
sim = ph.StreamPrediction(model, features=features, target=target, batch_size=batch_size, th=th).fit(df)
results = sim.results.drop(columns=["elapsed"])
```

    AdpRetrain detected a drift, discarding old data



```
# Print the results of each batch and the batches where a drift was reported.
print(results)
```

       batch  tp  fp  tn  fn  drifted  accuracy  precision    recall        f1
    0      1   0   0   0   0    False       NaN        NaN       NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN       NaN       NaN
    2      3  28   3  19   0    False      0.94   0.903226  1.000000  0.949153
    3      4  27   3  20   0    False      0.94   0.900000  1.000000  0.947368
    4      5  21   4  25   0    False      0.92   0.840000  1.000000  0.913043
    5      6  11  12  13  14     True      0.48   0.478261  0.440000  0.458333
    6      7   0   0   0   0    False       NaN        NaN       NaN       NaN
    7      8  17  13  10  10    False      0.54   0.566667  0.629630  0.596491
    8      9  17  11  12  10    False      0.58   0.607143  0.629630  0.618182
    9     10  11  18   9  12    False      0.40   0.379310  0.478261  0.423077



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.673469387755102 Recall 0.7415730337078652 F1 0.7058823529411764 Accuracy 0.6857142857142857



```
# Show the detected drifts over each feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(df)), df[feature], s=10, c=np.where(df[target] == "True", "red", "black"))
    plt.ylabel(feature)
    plt.axvline(250, color="blue", linestyle="--")
    for drift_index in sim.drifts:
        plt.axvline(drift_index * batch_size, color="red", linestyle=":")
    plt.show()
```


    
![png](fig/dfr_fedd/output_21_0.png)
    



    
![png](fig/dfr_fedd/output_21_1.png)
    



```
# Count the missing predictions: rows of each batch that the model could not classify
# because it was not trained yet (initial warmup, or waiting for new data after a drift).
missing = batch_size - results[["tp", "fp", "tn", "fn"]].sum(axis=1)
total = len(results) * batch_size
print(f"Missing predictions: {missing.sum()} of {total} ({missing.sum() / total:.0%})")
```

    Missing predictions: 150 of 500 (30%)



```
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
```


    
![png](fig/dfr_fedd/output_23_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-04 07:49:54.795351

