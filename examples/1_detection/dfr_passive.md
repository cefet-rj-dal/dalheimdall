# Passive Baseline (`DfrPassive`) — Drift Detection Example

DfrPassive is a blind-retrain baseline that reports drift on every observation or batch, serving as a passive adaptation benchmark against active drift detectors.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. doi:10.1145/2523813

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrPassive`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import numpy as np
import dalheimdall as ph

detector = ph.DfrPassive()
detector.fit(np.arange(10, dtype=float))
print("Drift detected:", detector.drifted)
print("Output rows   :", len(detector.drifter_output))
```

    Drift detected: True
    Output rows   : 10
    
