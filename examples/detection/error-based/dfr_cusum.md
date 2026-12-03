# CUSUM Example

CUSUM is a sequential detector that accumulates evidence of persistent deviation. In model monitoring, it is naturally applied to a binary error stream, making it a practical detector for **real concept drift**.

**Reference:** Muthukrishnan, S., Berg, E., and Wu, Y. (2007). *Sequential change detection on data streams*. IEEE ICDMW. <doi:10.1109/ICDMW.2007.89>

## Learning goal

This example shows how to turn a simple prediction rule into a binary monitored signal and feed that signal into a detector that focuses on performance changes.


```
# Load dalheimdall and the synthetic benchmark stream.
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
# Load the stream and derive a simple binary error-like signal.
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_virtual_drift"].copy()
data["prediction"] = st_drift_examples["uv_virtual_drift"]["serie"] > 4
```


```
# Plot the binary monitored stream used by CUSUM.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["prediction"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_cusum/output_4_0.png)
    



```
# Instantiate the CUSUM detector.
model = ph.DfrCusum()
```


```
# Update the detector sequentially over the binary stream.
sim = ph.StreamDetection(model).fit(data["prediction"])
detection = sim.events
```


```
# Print the drift alarms produced by the detector.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    257  257   True  drift



```
# Map the drift alarms back onto the original numeric series.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_cusum/output_8_0.png)
    

