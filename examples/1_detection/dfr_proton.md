# PROTON (`DfrProton`) — Drift Detection Example

PROTON combines a base OOD score with dynamically updated class prototypes built from high-confidence test-time embeddings, weighting the two scores according to online score variance.

**Reference:** Das, A., Wasalathilaka, N., Lu, Y., Dukre, A., Mahapatra, D., Khan, S., and Razzak, I. (2026). *PROTON: Prototype-Based Test-Time Online OOD Detection for Medical VLMs*. arXiv:2606.20913; Ming, Y., et al. (2022). *Delving into out-of-distribution detection with vision-language representations*. NeurIPS 2022, 35, 35087-35102.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrProton`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(25)
in_dist = pd.DataFrame({
    "e1": rng.normal(1.0, 0.1, 40), "e2": rng.normal(0.0, 0.1, 40),
    "p1": rng.uniform(0.85, 0.99, 40), "p2": rng.uniform(0.01, 0.15, 40),
})
ood = pd.DataFrame({
    "e1": rng.normal(-1.0, 0.2, 20), "e2": rng.normal(1.0, 0.2, 20),
    "p1": rng.uniform(0.45, 0.55, 20), "p2": rng.uniform(0.45, 0.55, 20),
})
stream = pd.concat([in_dist, ood], ignore_index=True)

detector = ph.DfrProton(embedding_cols=["e1", "e2"], prob_cols=["p1", "p2"], k_min=5, threshold=0.6)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(detector.drifter_output["score"], label="PROTON OOD score")
ax.axvline(40, color="crimson", linestyle="--", label="OOD onset")
ax.set_title("DfrProton — Online Prototype OOD Score")
ax.set_xlabel("Observation")
ax.set_ylabel("Score")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_proton/output_1_1.png)
    

