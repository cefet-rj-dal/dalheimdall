# InDiD (Instant Disorder Detection) Example

`DfrIndid` wraps a sequence-to-sequence LSTM model trained with the InDiD (or BCE) loss (`indid()`) to output the probability of a change point at every step of an incoming stream. It detects **virtual concept drift**.

**Reference:** Romanenkova, E., Stepikin, A., Morozov, M., and Zaytsev, A. (2022). *InDiD: Instant disorder detection via a principled neural network*. Proceedings of the 30th ACM International Conference on Multimedia, 3152-3162. <doi:10.1145/3503161.3548182>

## Learning goal

This example shows the two-step workflow of `DfrIndid`:

1. generate labelled training sequences and train an `indid()` model;
2. wrap the trained model in `DfrIndid` and monitor a new stream;
3. inspect the step-by-step change probabilities in `drifter_output`;
4. plot the probability curve and the detected drift point.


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
# Build labelled training sequences (half with a change point, half stationary).
def make_sequences(n):
    change = rng.integers(2, 33, n)
    change[: n // 2] = 33
    steps = np.arange(1, 33)
    x = np.vstack([rng.normal(np.where(steps < c, 1, 6), 1) for c in change])
    labels = np.vstack([(steps >= c).astype(float) for c in change])
    return {"x": x, "labels": labels}


train = make_sequences(160)
```


```
# Train the InDiD model and monitor a new stream with a shift at observation 21.
indid_model = ph.indid(train["x"], train["labels"], T=8, learning_rate=0.02, epochs=25, seed=1)
stream = pd.DataFrame({"value": np.concatenate([rng.normal(1, 1, 20), rng.normal(6, 1, 12)])})
detector = ph.DfrIndid(indid_model, threshold=0.5).fit(stream)
```


```
# Inspect probabilities and first drift alarm.
out = detector.drifter_output
drifts = np.flatnonzero(out["probability"] > 0.5)
print(drifts)
```

    [ 9 16 20 21 22 23 24 25 26 27 29 30 31]



```
# Plot the InDiD change probability curve.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["probability"], marker="o")
plt.ylim(0, 1)
plt.xlabel("Observation")
plt.ylabel("Change probability")
plt.title("DfrIndid output")
plt.axhline(0.5, color="blue", linestyle="--")
if len(drifts) > 0:
    plt.axvline(drifts[0], color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_indid/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:47.685030

