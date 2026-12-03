# Student-Teacher Unsupervised Drift Detection (STUDD) Example

`DfrStudd` trains a student model to mimic a teacher classifier on initial data and monitors the student-teacher disagreement stream with Page-Hinkley. True labels are requested only after a drift alarm to retrain the models. It detects **virtual concept drift** affecting the decision boundary.

**Reference:** Cerqueira, V., Gomes, H. M., Bifet, A., and Torgo, L. (2023). *STUDD: A student-teacher method for unsupervised concept drift detection*. Machine Learning, 112, 4351-4378. <doi:10.1007/s10994-022-06188-7>

## Learning goal

This example shows how to run `DfrStudd` with a `pydaltoolbox` classifier:

1. build a 2D classification stream where observations concentrate near the class boundary after row 1200;
2. wrap a random forest teacher (`ClaRf`) inside `DfrStudd`;
3. run `fit()` and inspect the drift alarms and number of labels requested (`model.labels_used`);
4. visualize the disagreement stream and detected drifts.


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
# Two classes separated by x1 + x2 = 0; after row 1200 points cluster near the boundary.
n = 2400
x = rng.standard_normal((n, 2))
x[1200:, 1] = -x[1200:, 0] + rng.normal(0, 0.2, 1200)
y = np.where(x[:, 0] + x[:, 1] > 0, "a", "b")
stream = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "class": y})
```


```
# Configure teacher classifier and run STUDD.
teacher = dal.ClaRf("class", ["a", "b"], ntree=20)
detector = ph.DfrStudd(
    teacher,
    detector=ph.DfrPageHinkley(delta=0.001, threshold=20),
    window_size=400,
    seed=1,
)
model = detector.fit(stream)
drifts = np.flatnonzero(model.drifter_output["drift"] == 1)
print(drifts)
print(f"Labels used: {model.labels_used} out of {len(stream)}")
```

    [1396]
    Labels used: 800 out of 2400



```
# Plot the rolling student-teacher mimicking error and detected drifts.
err = model.drifter_output["error"]
rolling_err = err.fillna(0).rolling(50).mean()
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(rolling_err)), rolling_err)
plt.xlabel("Observation")
plt.ylabel("Rolling mimicking error")
plt.title("DfrStudd mimicking error and alarms")
plt.axvline(1200, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_studd/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:22.308682

