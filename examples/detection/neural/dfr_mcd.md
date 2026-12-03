# Maximum Concept Discrepancy (MCD-DD) Example

`DfrMcd` trains a contrastive set encoder over sample sets drawn from sub-windows and signals **virtual concept drift** when the Maximum Concept Discrepancy (MCD) between consecutive sub-window concepts exceeds a learned quantile threshold.

**Reference:** Wan, K., Liang, Y., and Yoon, S. (2024). *Online drift detection with maximum concept discrepancy*. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2924-2935. <doi:10.1145/3637528.3672016>

## Learning goal

This example shows how to run `DfrMcd` on a multivariate mixture stream:

1. build a 3D Gaussian mixture stream whose component weights shift mid-stream;
2. configure `DfrMcd` with compact window and network sizes for fast execution;
3. inspect `mcd` and `threshold` in `drifter_output`;
4. plot the MCD score against the learned threshold.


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
# Mixture of two 3D Gaussians whose weight changes after row 1200.
def mixture(n, p):
    wide = rng.uniform(size=n) > p
    return rng.normal(20, np.where(wide, 50, 10)[:, None], size=(n, 3))


stream = pd.DataFrame(np.vstack([mixture(1200, 0.2), mixture(800, 0.8)]), columns=["V1", "V2", "V3"])
```


```
# Fit MCD-DD with compact sub-window and encoder parameters.
detector = ph.DfrMcd(
    window_size=400,
    n_sub=5,
    m=15,
    k=6,
    hidden_size=16,
    output_size=16,
    epochs=1,
    seed=1,
)
model = detector.fit(stream)
```


```
# Inspect evaluated windows and detected drifts.
out = model.drifter_output
evaluated = np.flatnonzero(out["mcd"].notna())
print(out.iloc[evaluated].rename_axis("idx").reset_index())
drifts = np.flatnonzero(out["mcd"] > out["threshold"])
print(drifts)
```

         idx       mcd  threshold
    0    479  0.600198   0.814372
    1    559  0.477601   0.767554
    2    639  0.520383   0.797803
    3    719  0.435482   0.716131
    4    799  0.474420   0.744780
    5    879  0.621869   0.961583
    6    959  0.575998   0.938136
    7   1039  0.493399   0.741539
    8   1119  0.541183   0.939963
    9   1199  0.498688   0.752946
    10  1279  0.746273   0.866797
    11  1359  0.438571   0.898135
    12  1439  0.486070   0.921578
    13  1519  0.397766   0.831973
    14  1599  0.389514   0.755558
    15  1679  0.509536   0.615377
    16  1759  0.404906   0.659118
    17  1839  0.431303   0.723789
    18  1919  0.555367   0.780996
    19  1999  0.550300   0.850805
    []



```
# Plot MCD score vs. threshold on evaluated windows.
plt.figure(figsize=(8, 4))
plt.plot(evaluated, out["mcd"].iloc[evaluated], marker="o")
plt.plot(evaluated, out["threshold"].iloc[evaluated], color="blue", linestyle="--")
plt.xlabel("Observation")
plt.ylabel("MCD")
plt.title("DfrMcd discrepancy vs. threshold")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_mcd/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:48.516716

