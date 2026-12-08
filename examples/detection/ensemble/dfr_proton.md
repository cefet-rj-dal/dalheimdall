# PROTON (Prototype-Based Test-Time Online OOD Detection) Example

`dfr_proton` computes an online out-of-distribution (OOD) score for the outputs of a frozen model with an embedding space. It keeps a confidence-gated bank of embeddings per predicted class and fuses the cosine distance to the nearest class prototype with the base confidence (MCM) score through a variance-driven weight. It targets **virtual concept drift** (covariate/OOD shift).

**Reference:** Das, A., Wasalathilaka, N., Lu, Y., Dukre, A., Mahapatra, D., Khan, S., and Razzak, I. (2026). *PROTON: Prototype-Based Test-Time Online OOD Detection for Medical VLMs*. arXiv:2606.20913.

## Learning goal

This example is a compact template for prototype-based online OOD monitoring with dalheimdall. It shows how `dfr_proton` catches covariate-shifted inputs that a frozen model still classifies confidently:

1. build a stream of 3D embeddings and class probabilities with an OOD/covariate-shifted tail starting at observation 100;
2. fit `dfr_proton` specifying `embedding_cols` and `prob_cols`;
3. inspect `score`, `base_score`, `proto_score` and `alpha` in `drifter_output`;
4. plot the fused PROTON score across the stream.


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
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Two in-distribution classes followed by 20 covariate-shifted inputs with high confidence.
def make_rows(n, center, p1):
    e = rng.normal(0, 0.05, (n, 3)) + np.asarray(center)
    return pd.DataFrame({"e1": e[:, 0], "e2": e[:, 1], "e3": e[:, 2], "p1": p1, "p2": 1 - p1})


stream = pd.concat([
    make_rows(50, [1, 0, 0], 0.9),
    make_rows(50, [0, 1, 0], 0.1),
    make_rows(20, [0, 0, 1], 0.9),
], ignore_index=True)
```


```
# Instantiate and fit PROTON over the embedding + probability stream.
detector = ph.dfr_proton(
    embedding_cols=["e1", "e2", "e3"],
    prob_cols=["p1", "p2"],
)
model = detector.fit(stream)
out = model.drifter_output
print(out[["score", "base_score", "proto_score", "alpha"]].tail(10))
```

            score  base_score  proto_score     alpha
    110 -0.322036        -0.9     0.762339  0.652319
    111 -0.286721        -0.9     0.863912  0.652319
    112 -0.325005        -0.9     0.753800  0.652319
    113 -0.326855        -0.9     0.748480  0.652319
    114 -0.306994        -0.9     0.805602  0.652319
    115 -0.345920        -0.9     0.693644  0.652319
    116 -0.331999        -0.9     0.733685  0.652319
    117 -0.319846        -0.9     0.768638  0.652319
    118 -0.367249        -0.9     0.632298  0.652319
    119 -0.341359        -0.9     0.706762  0.652319
    


```
# Plot the fused PROTON OOD score; notice the jump after observation 100.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["score"])
plt.xlabel("Observation")
plt.ylabel("PROTON OOD score")
plt.title("dfr_proton fused OOD score")
plt.axvline(100, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_proton/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-08 02:37:10.706557
    
