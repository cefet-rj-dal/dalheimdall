# Ensemble Drift Detector (CEDD / FEDD) Example

`DfrEnsemble` combines multiple drift detectors using crisp voting (CEDD) or fuzzy voting over a tolerance window `k` (FEDD), supporting `"majority"`, `"efer"` and `"threshold"` voting rules. The drift type depends on the member detectors.

**Reference:** Giusti Tavares, L., Carvalho, L., Machado, R., Carvalho, D., Pacitti, E., Porto, F., and Ogasawara, E. (2025). *Fuzzy Ensemble for Concept Drift Detection*. International Joint Conference on Neural Networks (IJCNN).

## Learning goal

This example compares crisp and fuzzy ensemble voting on a univariate stream:

1. build a stream with a clear shift in the mean;
2. combine `DfrPageHinkley`, `DfrKswin` and `DfrAdwin` inside `DfrEnsemble`;
3. compare crisp majority (`tolerance = 0`) with fuzzy majority (`tolerance = 50`);
4. visualize the fuzzy ensemble detections on the stream.


```
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```


```
# Load the synthetic univariate stream.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Define the ensemble members.
members_crisp = {
    "ph": ph.DfrPageHinkley(target_feat="serie"),
    "kswin": ph.DfrKswin(target_feat="serie", seed=1),
    "adwin": ph.DfrAdwin(target_feat="serie"),
}
members_fuzzy = {
    "ph": ph.DfrPageHinkley(target_feat="serie"),
    "kswin": ph.DfrKswin(target_feat="serie", seed=1),
    "adwin": ph.DfrAdwin(target_feat="serie"),
}
```


```
# Run crisp majority (tolerance = 0) and fuzzy majority (tolerance = 50).
crisp = ph.DfrEnsemble(members_crisp, voting="majority", tolerance=0).fit(serie)
fuzzy = ph.DfrEnsemble(members_fuzzy, voting="majority", tolerance=50).fit(serie)
print(crisp.events)
print(fuzzy.events)
```

    []
    [203, 282, 478]



```
# Plot the stream with fuzzy ensemble detections overlaid.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.xlabel("Observation")
plt.ylabel("serie")
plt.title("DfrEnsemble (FEDD) detections")
for idx in fuzzy.events:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_ensemble/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:07.210058

