# Multi-Criteria Example

`DfrMultiCriteria` combines several distribution-based detectors into a single decision. Here it combines Page-Hinkley, which reacts to shifts of the mean, with KSWIN, which reacts to any change of the distribution, and reports a drift as soon as either of them does (`combination = "or"`).

In this example, the combined detectors monitor the input feature, so the interpretation is **virtual concept drift**.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example is a compact template for online prediction with several distribution-based detectors combined into a single decision.


```
# Load dalheimdall and the built-in synthetic data stream.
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
# Load the univariate stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
df = st_drift_examples["uv_vct_real_drift"].copy()
```


```
# Plot the stream, coloured by the target.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df["target"], "red", "black"))
plt.show()
```


    
![png](fig/dfr_multi_criteria/output_4_0.png)
    



```
# Define features
features = ["serie"]

## Force Target as Factor
target = "target"
df[target] = df[target].astype(str)
slevels = sorted(df[target].unique())

# Model threshold
th = 0.5

# Simulation parameters
batch_size = 50
warmup_size = batch_size * 2
# Define the AdpRetrain model
model = ph.AdpRetrain(
    model=dal.ClaDtree(target, slevels, random_state=seed),  # Decision Tree Classifier
    drift_method=ph.DfrMultiCriteria({"ph": ph.DfrPageHinkley(target_feat="serie"), "kswin": ph.DfrKswin(target_feat="serie", window_size=100, stat_size=50, alpha=0.0001)}, combination="or"),  # Using Page-Hinkley or KSWIN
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

       batch  tp  fp  tn  fn  drifted  accuracy  precision  recall        f1
    0      1   0   0   0   0    False       NaN        NaN     NaN       NaN
    1      2   0   0   0   0    False       NaN        NaN     NaN       NaN
    2      3  28   0  22   0    False      1.00   1.000000     1.0  1.000000
    3      4  24   0  26   0    False      1.00   1.000000     1.0  1.000000
    4      5  32   0  18   0    False      1.00   1.000000     1.0  1.000000
    5      6   0   0  27  23     True      0.54        NaN     0.0       NaN
    6      7   0   0   0   0    False       NaN        NaN     NaN       NaN
    7      8  27   2  21   0    False      0.96   0.931034     1.0  0.964286
    8      9  28   0  22   0    False      1.00   1.000000     1.0  1.000000
    9     10  32   1  17   0    False      0.98   0.969697     1.0  0.984615



```
# Calculate metrics
print(f"Precision {sim.summary['precision']} Recall {sim.summary['recall']} F1 {sim.summary['f1']} Accuracy {sim.summary['accuracy']}")
```

    Precision 0.9827586206896551 Recall 0.8814432989690721 F1 0.9293478260869564 Accuracy 0.9257142857142857



```
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(df)), df["serie"], s=10, c=np.where(df[target] == "True", "red", "black"))
plt.axvline(250, color="blue", linestyle="--")
for drift_index in sim.drifts:
    plt.axvline(drift_index * batch_size, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_multi_criteria/output_9_0.png)
    

