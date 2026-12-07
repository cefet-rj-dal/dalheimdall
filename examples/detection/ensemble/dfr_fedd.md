# Fuzzy Ensemble Drift Detector (FEDD) Example

`dfr_fedd` runs several distribution-based detectors in parallel and combines their alarms by voting. With `tolerance > 1`, each alarm gives a triangular fuzzy vote that decays over `tolerance` observations (FEDD), so members that fire at nearby, but not identical, positions can reinforce each other. With `tolerance <= 1`, only simultaneous alarms count (crisp voting, CEDD). The voting rule can be `"majority"`, `"efer"` or `"threshold"`. Because the members are unsupervised distribution-based detectors, the ensemble detects **virtual concept drift**.

**Reference:** Giusti Tavares, L., Lima, J., Melo, M., Chen, C., Garibaldi, J., Scatena, G. S., Costa, A. H. R., Gomi, E. S., Salles, R., Pacitti, E., Santos, I., Siqueira, I. G., Carvalho, D., Coutinho, R., Porto, F., and Ogasawara, E. (2025). *Fuzzy-based ensemble method for robust concept drift detection in multivariate time series*. International Joint Conference on Neural Networks (IJCNN). <doi:10.1109/IJCNN64981.2025.11228919>

## Learning goal

This example is a compact template for ensemble drift monitoring with dalheimdall. FEDD is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`). The ensemble combines three members: a Levene-based detector (LBDD) on each feature and the multivariate KLDIST detector. On its own, the LBDD of `serie1` raises false alarms before the drift; the majority vote filters them out.


```
# Load dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()
```


```
# Plot the features monitored by FEDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_fedd/output_6_0.png)
    



    
![png](fig/dfr_fedd/output_6_1.png)
    



```
# Instantiate the FEDD detector.
# Combine an LBDD on each feature with a multivariate KLDIST. A drift is reported when the
# fuzzy votes of a majority of the members, spread over 30 observations, agree.
model = ph.dfr_fedd(
    {
        "lbdd_serie1": ph.dfr_lbdd(target_feat="serie1", window_size=40, alpha=0.01),
        "lbdd_serie2": ph.dfr_lbdd(target_feat="serie2", window_size=40, alpha=0.01),
        "kldist": ph.dfr_kldist(window_size=100, threshold=0.1, breaks=10),
    },
    voting="majority",
    tolerance=30,
)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where FEDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    269  269   True  drift



```
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```


    
![png](fig/dfr_fedd/output_10_0.png)
    



    
![png](fig/dfr_fedd/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by FEDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_fedd/output_13_0.png)
    



    
![png](fig/dfr_fedd/output_13_1.png)
    



```
# Instantiate the FEDD detector.
# Combine an LBDD on each feature with a multivariate KLDIST. A drift is reported when the
# fuzzy votes of a majority of the members, spread over 30 observations, agree.
model = ph.dfr_fedd(
    {
        "lbdd_serie1": ph.dfr_lbdd(target_feat="serie1", window_size=40, alpha=0.01),
        "lbdd_serie2": ph.dfr_lbdd(target_feat="serie2", window_size=40, alpha=0.01),
        "kldist": ph.dfr_kldist(window_size=100, threshold=0.1, breaks=10),
    },
    voting="majority",
    tolerance=30,
)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where FEDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    291  291   True  drift



```
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```


    
![png](fig/dfr_fedd/output_17_0.png)
    



    
![png](fig/dfr_fedd/output_17_1.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 21:32:39.032892

