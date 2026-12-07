# Student-Teacher Unsupervised Drift Detection (STUDD) Example

`dfr_studd` trains a teacher classifier on an initial labelled window and a student classifier that imitates the teacher's predictions. During monitoring, it uses no labels: each observation is classified by both models, and Page-Hinkley monitors the stream of disagreements between them. When the inputs move to a region where the two models disagree, an alarm is raised and the labels of the most recent window are requested to retrain both models. STUDD detects **virtual concept drift** that affects the models' decisions.

**Reference:** Cerqueira, V., Gomes, H. M., Bifet, A., and Torgo, L. (2023). *STUDD: A student-teacher method for unsupervised concept drift detection*. Machine Learning, 112, 4351-4378. <doi:10.1007/s10994-022-06188-7>

## Learning goal

This example is a compact template for student-teacher drift monitoring with dalheimdall. STUDD is applied to two bivariate streams whose distribution changes at observation 250: a mean shift (`mv_vct_real_drift`) and a variance shift (`mv_vdp_real_drift`). The `target` column of each stream is the class used to train the teacher.

The student must be a different kind of model than the teacher. A copy of the teacher would learn the same decision rule and agree with it everywhere, even after the drift. In this example, the teacher is an SVM and the student is a k-nearest neighbours classifier. They agree on the training region but disagree on the regions the drifted observations move into.


```
# Load pydaltoolbox, dalheimdall and the built-in synthetic data streams.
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
# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]
```

## Mean shift (`mv_vct_real_drift`)

Both features shift their mean by +15 at observation 250.


```
# Load the stream with a mean shift and turn the boolean target into class labels.
data = st_drift_examples["mv_vct_real_drift"].copy()
data["target"] = np.where(data["target"], "yes", "no")
```


```
# Plot the features monitored by STUDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_studd/output_6_0.png)
    



    
![png](fig/dfr_studd/output_6_1.png)
    



```
# Instantiate the STUDD detector.
# Train an SVM teacher and a k-NN student on the first 150 rows, and monitor their
# disagreements with Page-Hinkley.
model = ph.dfr_studd(
    dal.ClaSvm("target", ["no", "yes"]),
    student=dal.ClaKnn("target", ["no", "yes"], k=5),
    detector=ph.dfr_page_hinkley(min_instances=10, delta=0.001, threshold=4),
    window_size=150,
    seed=seed,
)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features + ["target"]])
detection = sim.events
```


```
# Print the positions where STUDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    252  252   True  drift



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


    
![png](fig/dfr_studd/output_10_0.png)
    



    
![png](fig/dfr_studd/output_10_1.png)
    


## Variance shift (`mv_vdp_real_drift`)

The standard deviation of both features grows from 1 to 2 at observation 250.


```
# Load the stream with a variance shift and turn the boolean target into class labels.
data = st_drift_examples["mv_vdp_real_drift"].copy()
data["target"] = np.where(data["target"], "yes", "no")
```


```
# Plot the features monitored by STUDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()
```


    
![png](fig/dfr_studd/output_13_0.png)
    



    
![png](fig/dfr_studd/output_13_1.png)
    



```
# Instantiate the STUDD detector.
# Train an SVM teacher and a k-NN student on the first 150 rows, and monitor their
# disagreements with Page-Hinkley.
model = ph.dfr_studd(
    dal.ClaSvm("target", ["no", "yes"]),
    student=dal.ClaKnn("target", ["no", "yes"], k=5),
    detector=ph.dfr_page_hinkley(min_instances=10, delta=0.001, threshold=4),
    window_size=150,
    seed=seed,
)
```


```
# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features + ["target"]])
detection = sim.events
```


```
# Print the positions where STUDD detected drift.
print(detection[detection["type"] == "drift"])
```

         idx  event   type
    263  263   True  drift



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


    
![png](fig/dfr_studd/output_17_0.png)
    



    
![png](fig/dfr_studd/output_17_1.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 21:49:40.503421

