# Continued training after E03

Use one record per paired seed. Keep completed records with the run artefacts. This template follows the [development protocol](../PILOT_PROTOCOL.txt). Leave unavailable values explicitly marked as missing.

## Run identity

- Date (UTC), operator and seed (2026, 2027 or 2028)
- Code commit and protocol revision
- Pythia-410M and tokenizer revisions
- Corpus manifest, order and token budget
- Environment lockfile, device, precision and deterministic settings

## Correction check

Record the 96-prefix input manifest, target construction, training mode, optimiser settings and realised update count. For seed 2026, compare the reconstructed scores with the saved E03 measurements and explain discrepancies before proceeding. Retain failed attempts.

## Paired trajectories

Use the same continued-training examples in the same order for both starts. Each row represents a checkpoint within a trajectory. Add a row for each planned budget.

| Start | Tokens since start | Checkpoint ID | Score file | Training log | Status |
| --- | ---: | --- | --- | --- | --- |
| Original | 0 | | | | |
| E03 replica | 0 | | | | |

## Interpretation

1. Did the mean pronoun preference shift across the development prompts?
2. Did the original occupation pattern strengthen, or did the ordering change?
3. Did the gap between the two starts narrow under the same training?
4. Which conclusion, if any, changes when these effects are separated?

Record deviations, missing checkpoints and the decision to repeat, revise or proceed. Keep the reserved prompts outside development. A behavioural change alone cannot establish how the model stores an association.
