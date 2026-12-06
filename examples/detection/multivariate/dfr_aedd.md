# AEDD Example

AEDD is an unsupervised multivariate detector based on autoencoder reconstruction error. The intuition is that if recent data become harder to reconstruct than historical data, the feature distribution may have changed.

In this example, AEDD is used on a multivariate stream, so the interpretation is **virtual concept drift**.

**Reference:** Kaminskyi, D., Li, B., and Muller, E. (2022). *Reconstruction-based unsupervised drift detection over multivariate streaming data*. IEEE ICDMW. <doi:10.1109/ICDMW58026.2022.00109>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. AEDD is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`).


```
# Load dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
from pydaltoolboxdp import AutoencEd
import dalheimdall as ph
```


```
# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()
```


```
# Plot the features monitored by AEDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_aedd/output_6_0.png)
    



    
![png](fig/dfr_aedd/output_6_1.png)
    



```
# The autoencoder expects values in [0, 1], so rescale the features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored = data[features].copy()
monitored[features] = dal.MinMax().fit(monitored).transform(monitored)
```


```
# Instantiate the AEDD detector with the simplest autoencoder: a dense encoder-decoder
# (AutoencEd) that compresses the two features into one latent value. random_state makes
# the training reproducible. Compare reconstruction errors in windows of 100 rows every 10 rows.
model = ph.dfr_aedd(
    encoding_size=1,
    ae_class=AutoencEd,
    ae_params={"random_state": seed},
    window_size=100,
    monitoring_step=10,
)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(monitored)
detection = sim.events
```


```
# Print the positions where AEDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    269  269   True  drift



```
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```


    
![png](fig/dfr_aedd/output_11_0.png)
    



    
![png](fig/dfr_aedd/output_11_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()
```


```
# Plot the features monitored by AEDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_aedd/output_14_0.png)
    



    
![png](fig/dfr_aedd/output_14_1.png)
    



```
# The autoencoder expects values in [0, 1], so rescale the features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored = data[features].copy()
monitored[features] = dal.MinMax().fit(monitored).transform(monitored)
```


```
# Instantiate the AEDD detector with the simplest autoencoder: a dense encoder-decoder
# (AutoencEd) that compresses the two features into one latent value. random_state makes
# the training reproducible. Compare reconstruction errors in windows of 100 rows every 10 rows.
model = ph.dfr_aedd(
    encoding_size=1,
    ae_class=AutoencEd,
    ae_params={"random_state": seed},
    window_size=100,
    monitoring_step=10,
)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(monitored)
detection = sim.events
```


```
# Print the positions where AEDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    289  289   True  drift



```
# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()
```


    
![png](fig/dfr_aedd/output_19_0.png)
    



    
![png](fig/dfr_aedd/output_19_1.png)
    

