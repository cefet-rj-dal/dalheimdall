# Inactive Baseline (`DfrInactive`) — Drift Detection Example

DfrInactive is a no-op baseline detector that never raises a drift alarm, useful for establishing the lower-bound static-model performance in adaptation benchmarks.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. doi:10.1145/2523813

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrInactive`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import numpy as np
import dalheimdall as ph

detector = ph.DfrInactive()
detector.fit(np.arange(50, dtype=float))
print("Drift detected:", detector.drifted)
print("Output rows   :", len(detector.drifter_output))
```

    Drift detected: False
    Output rows   : 50
    
