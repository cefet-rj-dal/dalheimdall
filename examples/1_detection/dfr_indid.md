# InDiD (`DfrIndid`) — Drift Detection Example

InDiD trains a sequence-to-sequence LSTM with an expected-detection-delay and false-alarm objective (`indid()`) and deploys it online via `DfrIndid` to flag change points in sequential streams.

**Reference:** Romanenkova, E., Stepikin, A., Morozov, M., and Zaytsev, A. (2022). *InDiD: Instant disorder detection via a principled neural network*. ACM Multimedia, 3152-3162. doi:10.1145/3503161.3548182

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrIndid`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(24)
x = np.zeros((10, 24, 2))
y = np.zeros((10, 24))
for i in range(10):
    x[i, :12] = rng.normal(0.0, 0.3, size=(12, 2))
    x[i, 12:] = rng.normal(3.0, 0.3, size=(12, 2))
    y[i, 12:] = 1.0

model = ph.indid(x, y, hidden_size=8, epochs=15, learning_rate=0.05, seed=24)
detector = ph.DfrIndid(model, threshold=0.5)
detector.fit(pd.DataFrame(x[0], columns=["x1", "x2"]))
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(detector.drifter_output["probability"], label="Change probability")
ax.axhline(0.5, color="gray", linestyle=":", label="Threshold")
ax.axvline(12, color="crimson", linestyle="--", label="True change point")
ax.set_title("DfrIndid — Supervised Sequence-to-Sequence Disorder Detection")
ax.set_xlabel("Time step")
ax.set_ylabel("Probability")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_indid/output_1_1.png)
    

