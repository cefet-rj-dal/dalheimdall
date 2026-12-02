# Recurrent Concepts (`recurrent_incremental` / REMIND-I)

`recurrent_incremental()` (`AdpRecurrent`, the REMIND-I method) is a drift-adaptive classifier that **stores and reuses concepts** across recurring regimes: when a regime seen before comes back, it reactivates the concept it had already learned instead of training a new one. This example streams a recurring `A -> B -> A` regime through `StreamPrediction` and contrasts REMIND-I with the baseline `adapt_incremental()` (a single incrementally trained model, no reuse): the concept id that served the first `A` block **reappears** when `A` returns, while the baseline keeps one concept throughout.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. doi:10.1145/2523813


```
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

rng = np.random.default_rng(1)


def gen_regime(regime, n=100):
    # Each regime has its own feature shift and its own decision boundary, so a
    # model trained for A does not fit B and vice versa.
    x1 = rng.uniform(-1.0, 1.0, n) + (0.8 if regime == "B" else 0.0)
    x2 = rng.uniform(-1.0, 1.0, n)
    positive = (x2 > 0.3) if regime == "A" else (x2 < -0.3)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": positive.astype(int).astype(str)})


regimes = ["A", "A", "A", "B", "B", "B", "A", "A", "A"]  # 9 batches: A -> B -> A
df = pd.concat([gen_regime(r) for r in regimes], ignore_index=True)


def run_stream(workflow):
    sim = ph.StreamPrediction(workflow, features=["x1", "x2"], target="y", batch_size=100).fit(df)
    table = sim.results[["batch", "concept", "f1"]].copy()
    table.insert(1, "regime", regimes)
    return sim, table.round(3)


def concept_ids(sim):
    return " ".join("-" if pd.isna(c) else str(int(c)) for c in sim.results["concept"])


# REMIND-I: recurrent-concept model with a PSI selector and a small pool.
remind = ph.recurrent_incremental(
    method=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    train_size=250,
    numerical_cols=["x1", "x2"],
    n_slots=4,
    n_tiles=5,
)
sim_remind, res_remind = run_stream(remind)

# Baseline: a single incrementally trained model (no concept reuse).
baseline = ph.adapt_incremental(
    method=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    train_size=250,
)
sim_base, _ = run_stream(baseline)

print("REMIND-I — per-batch concept and F1:")
print(res_remind.to_string(index=False))
print("\nConcept ids — REMIND-I:", concept_ids(sim_remind))
print("Concept ids — baseline:", concept_ids(sim_base))
```

    REMIND-I — per-batch concept and F1:
     batch regime  concept    f1
         1      A      NaN   NaN
         2      A      NaN   NaN
         3      A      NaN   NaN
         4      B      1.0   NaN
         5      B      2.0 0.754
         6      B      2.0 1.000
         7      A      2.0   NaN
         8      A      1.0 1.000
         9      A      1.0 1.000
    
    Concept ids — REMIND-I: - - - 1 2 2 2 1 1
    Concept ids — baseline: - - - 1 1 1 1 1 1
    
