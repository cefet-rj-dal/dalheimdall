# EI-kMeans Example

`DfrEikmeans` partitions the feature space using equal-intensity k-means clusters learned on an initial training window and tests each subsequent window against the reference histogram with Pearson's chi-square test. It detects **virtual concept drift** in multivariate streams.

**Reference:** Liu, A., Lu, J., and Zhang, G. (2021). *Concept drift detection via equal intensity k-means space partitioning*. IEEE Transactions on Cybernetics, 51(6), 3198-3211. <doi:10.1109/TCYB.2020.2983962>

## Learning goal

This example shows how to run `DfrEikmeans` on a 2D stream with a shifting cluster:

1. build a 2D stream where one cluster shifts after row 700;
2. fit `DfrEikmeans` on the stream;
3. inspect the window p-values in `drifter_output`;
4. plot the p-value trajectory and detected drift windows.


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
# Two clusters; after 700 rows the right cluster moves.
def cluster(n, x):
    return pd.DataFrame({"x1": rng.normal(x, 1, n), "x2": rng.standard_normal(n)})


stream = pd.concat([cluster(350, 0), cluster(350, 5)], ignore_index=True).iloc[rng.permutation(700)]
drifted = pd.concat([cluster(150, 0), cluster(150, 6)], ignore_index=True).iloc[rng.permutation(300)]
full_stream = pd.concat([stream, drifted], ignore_index=True)
```


```
# Instantiate and run EI-kMeans over the stream.
detector = ph.DfrEikmeans(n_train=500, window_size=100, k=10, min_points=20)
model = detector.fit(full_stream)
```


```
# Inspect evaluated windows and detected drifts (p_value < 0.05).
out = model.drifter_output
evaluated = np.flatnonzero(out["p_value"].notna())
print(out.iloc[evaluated].rename_axis("idx").reset_index())
drifts = np.flatnonzero(out["p_value"] < 0.05)
print(drifts)
```

       idx  statistic   df   p_value
    0  599   8.761948  9.0  0.459532
    1  699   7.552294  9.0  0.579815
    2  799  34.116291  9.0  0.000085
    3  899  37.073157  9.0  0.000026
    4  999  36.701205  9.0  0.000030
    [799 899 999]



```
# Plot chi-square statistic across evaluated windows and mark detected drifts.
plt.figure(figsize=(8, 4))
plt.plot(evaluated, out["statistic"].iloc[evaluated], marker="o")
plt.xlabel("Observation")
plt.ylabel("Chi-square statistic")
plt.title("DfrEikmeans window test statistics")
plt.axvline(700, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_eikmeans/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:27.270773

