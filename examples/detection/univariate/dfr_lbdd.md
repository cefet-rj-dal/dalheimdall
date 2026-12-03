# LBDD Example

LBDD compares the variability of historical and recent windows using Levene's test. It is useful when the most relevant change is not the average level of the signal, but its dispersion.

In this example, LBDD is used for **virtual concept drift** detection.

**Reference:** Giusti, L., Carvalho, L., Gomes, A. T., Coutinho, R., Soares, J., and Ogasawara, E. (2021). *Analysing flight delay under concept drift*. Evolving Systems. <doi:10.1007/s12530-021-09415-z>

## Learning goal

This example is intended to show how a variance-oriented detector can be used in the same streaming workflow as the other dalheimdall methods.


```
# Load dalheimdall and the synthetic univariate stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the numeric stream monitored by the detector.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Plot the series before starting drift detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_lbdd/output_4_0.png)
    



```
# Instantiate the Levene-based detector.
model = ph.DfrLbdd(target_feat="serie", window_size=100)
```


```
# Update the detector over the stream and record each drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# Print the positions where LBDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    125  125   True  drift
    225  225   True  drift
    327  327   True  drift
    427  427   True  drift



```
# Overlay those drift points on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_lbdd/output_8_0.png)
    

