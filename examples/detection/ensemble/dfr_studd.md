# STUDD (`DfrStudd`) — Drift Detection Example

STUDD (Student-Teacher Unsupervised Drift Detection) trains a student model to mimic a teacher model's predictions and monitors the student-teacher disagreement rate with an error-based detector to flag **virtual/unsupervised concept drift**.

**Reference:** Cerqueira, V., Gomes, H. M., Bifet, A., and Torgo, L. (2023). *STUDD: A student-teacher method for unsupervised concept drift detection*. Machine Learning, 112, 4351-4378. doi:10.1007/s10994-022-06188-7

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrStudd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

rng = np.random.default_rng(26)
x1 = rng.normal(0.0, 1.0, size=(120, 2))
y1 = (x1[:, 0] > 0.0).astype(int)
x2 = rng.normal(3.0, 1.0, size=(120, 2))
y2 = (x2[:, 0] <= 3.0).astype(int)
stream = pd.DataFrame(np.vstack([x1, x2]), columns=["x1", "x2"])
stream["y"] = np.concatenate([y1, y2]).astype(str)

detector = ph.DfrStudd(
    teacher=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    window_size=60,
    seed=26,
)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(120, color="crimson", linestyle="--", label="Shift")
ax.set_title("DfrStudd — Student-Teacher Unsupervised Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_studd/output_1_1.png)
    

