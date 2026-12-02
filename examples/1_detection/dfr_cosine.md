# Cosine (`DfrCosine`) — Drift Detection Example

DfrCosine monitors the average pairwise cosine similarity between incoming multivariate vectors (such as embeddings) and a reference window, flagging **virtual concept drift** when similarity drops below a quantile or fixed threshold.

**Reference:** Nigenda, D., Karnin, Z., Zafar, M. B., Ramesha, R., Tan, A., Donini, M., and Kenthapadi, K. (2022). *Amazon SageMaker Model Monitor: A system for real-time insights into deployed machine learning models*. ACM SIGKDD, 3671-3681. doi:10.1145/3534678.3539145

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrCosine`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(13)
part1 = pd.DataFrame(rng.normal([2.0, 0.0, 0.0], 0.2, size=(60, 3)), columns=["x1", "x2", "x3"])
part2 = pd.DataFrame(rng.normal([0.0, 2.0, 0.0], 0.2, size=(60, 3)), columns=["x1", "x2", "x3"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrCosine(n_reference=40, window_size=10, threshold=0.5)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(detector.drifter_output.iloc[:, 0], label="Cosine score")
ax.axvline(60, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrCosine — Embedding Cosine Similarity Drift")
ax.set_xlabel("Observation")
ax.set_ylabel("Cosine score")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_cosine/output_1_1.png)
    

