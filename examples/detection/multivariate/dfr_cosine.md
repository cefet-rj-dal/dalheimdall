# Cosine Similarity Embedding Drift Example

`dfr_cosine` monitors high-dimensional embedding vectors by computing the average cosine similarity of each incoming embedding against a baseline reference set, averaged over a window. When the window score drops below `threshold`, a **virtual concept drift** is reported.

**Reference:** Nigenda, D., Karnin, Z., Zafar, M. B., Ramesha, R., Tan, A., Donini, M., and Kenthapadi, K. (2022). *Amazon SageMaker Model Monitor: A System for Real-Time Insights into Deployed Machine Learning Models*. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 3671-3681. <doi:10.1145/3534678.3539145>

## Learning goal

This example is a compact template for multivariate drift monitoring with dalheimdall. Cosine is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`). Because Cosine only sees the **direction** of each observation, the streams are first moved away from the origin, as justified in the next section.


```
# Load dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

## Why add a constant to the features?

Cosine scores each observation by the cosine of the angle between it and the average direction of the reference observations. It ignores how far an observation is from the origin, so it can only detect drifts that **change the direction** of the observations.

The synthetic streams are centred on the origin before the drift. Their observations point in every direction, so the reference has no stable direction: the average of their unit vectors is almost zero. Every score is then close to zero, both before and after the drift, and no threshold can separate the two periods.


```
from matplotlib import patheffects


# Average direction of a set of observations: the mean of their unit vectors.
# Its length is close to 1 when the observations point the same way and close to 0 when they do not.
def mean_direction(x):
    x = np.asarray(x, dtype=float)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).mean(axis=0)


# Plot a stream on the feature plane: observations before (black) and after (red) the drift,
# with arrows from the origin for the reference direction (first 200 rows, black) and the
# direction after the drift (red). Arrow length = 20 x length of the average direction.
def plot_directions(x):
    plt.figure(figsize=(8, 4))
    plt.scatter(x["serie1"][:250], x["serie2"][:250], s=10, facecolors="none", edgecolors="black")
    plt.scatter(x["serie1"][250:], x["serie2"][250:], s=10, facecolors="none", edgecolors="red")
    for rows, color in ((slice(0, 200), "black"), (slice(250, None), "red")):
        direction = 20 * mean_direction(x[rows])
        arrow = plt.annotate("", xy=direction, xytext=(0, 0), arrowprops=dict(color=color, width=1.5, headwidth=8))
        arrow.arrow_patch.set_path_effects([patheffects.withStroke(linewidth=4, foreground="white")])
    plt.scatter([0], [0], marker="+", color="black")
    plt.gca().set_aspect("equal", adjustable="datalim")
    plt.xlabel("serie1")
    plt.ylabel("serie2")
    plt.show()
```


```
# Plot the original mean-shift stream with its directions.
# The reference arrow is very short: the observations point in every direction.
original = st_drift_examples["mv_vct_real_drift"][features]
print("Reference average direction:", mean_direction(original[:200]).round(2))
plot_directions(original)
```

    Reference average direction: [-0.06 -0.07]



    
![png](fig/dfr_cosine/output_6_1.png)
    



```
# Cosine scores of the original stream: they stay near zero, before and after the drift.
scores = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9).fit(original).drifter_output["score"]
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(scores)), scores, s=10, facecolors="none", edgecolors="black")
plt.axhline(0.9, color="black", linestyle=":")
plt.ylim(-1.05, 1.05)
plt.ylabel("Cosine score")
plt.show()
```


    
![png](fig/dfr_cosine/output_7_0.png)
    


Adding a constant of 5 to `serie1` moves the stream away from the origin. Before the drift, the observations then point along the `serie1` axis, which gives the reference a clear direction. After the mean shift, the cloud moves to about (20, 15), which is a different direction, and the scores drop.

The constant goes to `serie1` only. Adding it to both features would move the cloud to (5, 5) before the drift and to (20, 20) after it, on the same diagonal, so the direction would not change and Cosine would not see the drift.


```
# Plot the shifted mean-shift stream with its directions.
# The reference arrow now points along serie1, and the arrow after the drift points elsewhere.
shifted = original.copy()
shifted["serie1"] = shifted["serie1"] + 5
print("Reference average direction:", mean_direction(shifted[:200]).round(2))
plot_directions(shifted)
```

    Reference average direction: [ 0.98 -0.01]



    
![png](fig/dfr_cosine/output_9_1.png)
    



```
# Cosine scores of the shifted stream: close to 1 before the drift and lower after it.
scores = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9).fit(shifted).drifter_output["score"]
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(scores)), scores, s=10, facecolors="none", edgecolors="black")
plt.axhline(0.9, color="black", linestyle=":")
plt.ylim(-1.05, 1.05)
plt.ylabel("Cosine score")
plt.show()
```


    
![png](fig/dfr_cosine/output_10_0.png)
    


After the shift the scores fall to about 0.77, which is still high in absolute terms, so this example uses `threshold=0.9` instead of the default 0.5. In the variance-shift stream the direction barely changes: the cloud only spreads out, so the alarm is driven by the scattered observations that point away from the reference. Averaging the scores over windows of 50 observations keeps a single alarm in both streams.

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift and add 5 to serie1 (see the section above).
data = st_drift_examples["mv_vct_real_drift"].copy()
data["serie1"] = data["serie1"] + 5
```


```
# Plot the features monitored by Cosine.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_cosine/output_13_0.png)
    



    
![png](fig/dfr_cosine/output_13_1.png)
    



```
# Instantiate the Cosine detector.
# Use the first 200 rows as reference and average the scores over windows of 50 rows.
model = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where Cosine detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    299  299   True  drift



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


    
![png](fig/dfr_cosine/output_17_0.png)
    



    
![png](fig/dfr_cosine/output_17_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift and add 5 to serie1 (see the section above).
data = st_drift_examples["mv_vdp_real_drift"].copy()
data["serie1"] = data["serie1"] + 5
```


```
# Plot the features monitored by Cosine.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_cosine/output_20_0.png)
    



    
![png](fig/dfr_cosine/output_20_1.png)
    



```
# Instantiate the Cosine detector.
# Use the first 200 rows as reference and average the scores over windows of 50 rows.
model = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events
```


```
# Print the positions where Cosine detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    299  299   True  drift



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


    
![png](fig/dfr_cosine/output_24_0.png)
    



    
![png](fig/dfr_cosine/output_24_1.png)
    

