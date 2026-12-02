# Concept Management Examples

Recurrent concept adaptation with `AdpRecurrent`, which maintains a pool of previously learned models (`ConceptPool`) so that returning regimes (`A -> B -> A`) can be recognized and reused instead of retrained from scratch.

- [recurrent_concepts.md](recurrent_concepts.md) — `AdpRecurrent` / `recurrent_ensemble`: compares concept pool reuse against incremental adaptation across recurring regimes.
