# Recurrent-concept model manager

`AdpRecurrent` is a drift-adaptive classifier that **stores and reuses concepts** across recurring
regimes: when a regime that was seen before comes back, the model reactivates the concept it had already
learned instead of training a new one from scratch. `recurrent_incremental()` is a ready-made derivation
of `AdpRecurrent` that reproduces the REMIND-I method with the published defaults (incremental
training of the active concept, a concept pool with a PSI selector and a learned limit).

This example contrasts it with the baseline `adapt_incremental()` (a single incrementally trained model,
no concept reuse) on a stream whose regime alternates `A -> B -> A`.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

See how the recurrent-concept model **reuses** a concept when an old regime returns (the answering
concept id cycles back), while a single-model baseline keeps one concept throughout.


```
# Load dalheimdall and pydaltoolbox (for the base classifier).
import pandas as pd
import numpy as np
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed to make the example reproducible.
rng = np.random.default_rng(1)
```


```
# Build a synthetic stream with a recurring regime: A -> B -> A.
# Each regime has its own feature shift and its own decision boundary, so a model
# trained for A does not fit B and vice versa.
def gen_regime(regime, n=100):
    x1 = rng.uniform(-1, 1, n) + (0.8 if regime == "B" else 0)
    x2 = rng.uniform(-1, 1, n)
    positive = (x2 > 0.3) if regime == "A" else (x2 < -0.3)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": positive.astype(str)})


regimes = [r for r in ["A", "B", "A"] for _ in range(3)]   # 9 batches of 100 rows (A,A,A,B,B,B,A,A,A)
batches = [gen_regime(r, n=100) for r in regimes]

features = ["x1", "x2"]
target = "target"
slevels = ["False", "True"]
```


```
# A helper that streams the batches through a model with stream_prediction and
# records, per batch, which concept answered (its id) and the F1.
def run_stream(model):
    df = pd.concat(batches, ignore_index=True)
    sim = ph.StreamPrediction(model, features=features, target=target, batch_size=100).fit(df)
    res = sim.results
    concept = res["concept"] if "concept" in res.columns else pd.Series([pd.NA] * len(res))
    concept = concept.astype("Int64")
    return pd.DataFrame({"batch": res["batch"], "regime": regimes,
                         "concept": concept, "f1": res["f1"].round(3)})
```


```
# REMIND-I: recurrent-concept model with a PSI selector and a small pool.
remind = ph.recurrent_incremental(
    method=dal.ClaNb(target, slevels),
    train_size=250,
    numerical_cols=features,
    n_slots=4,
    n_tiles=5,
)
res_remind = run_stream(remind)
print(res_remind)
```

       batch regime  concept     f1
    0      1      A     <NA>    NaN
    1      2      A     <NA>    NaN
    2      3      A     <NA>    NaN
    3      4      B        1    NaN
    4      5      B        2    NaN
    5      6      B        2  1.000
    6      7      A        2    NaN
    7      8      A        1  1.000
    8      9      A        1  0.984



```
# Baseline: a single incrementally trained model (no concept reuse).
baseline = ph.adapt_incremental(
    method=dal.ClaNb(target, slevels),
    train_size=250,
)
res_base = run_stream(baseline)
print(res_base)
```

       batch regime  concept     f1
    0      1      A     <NA>    NaN
    1      2      A     <NA>    NaN
    2      3      A     <NA>    NaN
    3      4      B        1    NaN
    4      5      B        1  0.921
    5      6      B        1  1.000
    6      7      A        1    NaN
    7      8      A        1  1.000
    8      9      A        1  0.984



```
# The recurrent model reuses a concept when regime A returns: the concept id
# that served the first A block reappears in the last A block. The baseline
# keeps a single concept the whole time.
def concept_ids(res):
    return " ".join("NA" if pd.isna(c) else str(c) for c in res["concept"])


print("REMIND-I  concept ids:", concept_ids(res_remind))
print("baseline  concept ids:", concept_ids(res_base))
```

    REMIND-I  concept ids: NA NA NA 1 2 2 2 1 1
    baseline  concept ids: NA NA NA 1 1 1 1 1 1

