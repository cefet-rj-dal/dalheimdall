# FastLR (`DfrFastlr`) — Drift Detection Example

FastLR maintains convex-hull blocks of a binary error stream to evaluate the maximum two-segment Bernoulli log-likelihood ratio in sub-quadratic time, detecting **real concept drift** whenever the score exceeds `tau`.

**Reference:** Tatti, N. (2019). *Fast likelihood-based change point detection*. ECML PKDD 2019, LNCS 11906, 662-677. doi:10.1007/978-3-030-46150-8_39

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrFastlr`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(4)
errors = np.concatenate([(rng.random(120) < 0.08).astype(int), (rng.random(120) < 0.45).astype(int)])

detector = ph.DfrFastlr(tau=6.0, eps=0.05)
drifts = []
for i, err in enumerate(errors):
    if detector.update_state(int(err)):
        drifts.append(i)
        detector.reset_state()

print("Detected drift indices:", drifts)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(np.convolve(errors, np.ones(15) / 15, mode="same"), label="Rolling error rate")
for d in drifts:
    ax.axvline(d, color="crimson", linestyle="--", label="Drift" if d == drifts[0] else None)
ax.set_title("DfrFastlr — Fast Likelihood-Ratio Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Error rate")
ax.legend()
```

    Detected drift indices: [164]
    


    
![png](fig/dfr_fastlr/output_1_1.png)
    

