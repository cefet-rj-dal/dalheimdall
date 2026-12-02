# Recurrent Concept Pool (`AdpRecurrent` / `recurrent_ensemble`)

This example demonstrates `recurrent_ensemble()` (`AdpRecurrent`) on a recurring concept stream (`A -> B -> A`), storing and reusing learned concepts in a `ConceptPool`.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. doi:10.1145/2523813


```
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

rng = np.random.default_rng(99)
x_a1 = rng.normal(0.0, 0.5, size=(80, 2))
y_a1 = (x_a1[:, 0] > 0.0).astype(int)
x_b = rng.normal(4.0, 0.5, size=(80, 2))
y_b = (x_b[:, 0] <= 4.0).astype(int)
x_a2 = rng.normal(0.0, 0.5, size=(80, 2))
y_a2 = (x_a2[:, 0] > 0.0).astype(int)

x = np.vstack([x_a1, x_b, x_a2])
y = np.concatenate([y_a1, y_b, y_a2]).astype(str)
df = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})

wf = ph.recurrent_ensemble(
    method=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    train_size=40,
    numerical_cols=["x1", "x2"],
    detector=ph.DfrAdwin(target_feat="x1", delta=0.002),
    memory=ph.MemoryBasic(),
    warmup_size=40,
)

for start in range(0, len(df), 20):
    batch = df.iloc[start : start + 20]
    wf.fit(batch[["x1", "x2"]], batch[["y"]])

stored = sum(1 for c in wf.model_manager.concept_storage if c.qty > 0)
print("Concepts stored in pool:", stored)
```

    Concepts stored in pool: 1
    
