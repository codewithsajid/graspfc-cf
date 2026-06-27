# Submitting to the leaderboard

A submission needs no motion planner. You run the audit on the released annotations,
which produces a report JSON, and add one row to `leaderboard/leaderboard.json` by
pull request.

## 1. Run the audit

Wrap your model behind the one-method `Predictor` interface (see
`audit/example_predictor.py` and [docs/reproduce.md](../docs/reproduce.md)) and score
it on the released set, writing the report:

```bash
python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes \
    --predictor mymodule:load --split novel --out runs/mymodel.json
```

The report JSON contains `cf_pair_auroc` (and its 95% CI), `pick_clear_accuracy`,
`within_grasp_auroc`, `n_pairs`, and a `per_family` breakdown. The harness calls your
`score()` twice per pair (clear cloud, obstacle-inserted cloud) at the same pose, so a
pose-only model lands at chance. No planner is involved.

## 2. Add your row

Append one entry to the `entries` list in `leaderboard/leaderboard.json`, matching the
existing schema:

```json
{
  "name": "YourModel",
  "regime": "R1",
  "input": "what your model sees, e.g. pose+cloud",
  "params": 1234567,
  "natural_auroc": 0.0,
  "cf_pair_auroc": 0.0,
  "within_grasp_auroc": null,
  "pick_clear_accuracy": null,
  "source": "link to your report / paper / code"
}
```

Field rules:

- **`regime`** is one of `R0` (yours, trained from scratch on the planner labels),
  `R1` (a re-implemented representation trained on the labels), `R2` (released weights
  on the authors' own data), or `reference`. See [docs/models.md](../docs/models.md).
- Use the **value the audit reported**, not a hand-edited number. Put `null` for any
  metric you did not run (for example `natural_auroc` if you only ran the
  counterfactual audit).
- **`source`** must point to something checkable (a paper, a repo, or the report JSON).

## 3. Open the pull request

Open a PR with:

- the updated `leaderboard/leaderboard.json`,
- the **obstacle families you ran** (each is a separate split: shape, placement,
  size, standoff, resting, transit, corridor). State which interventions your model
  survives and which it does not. A submission that runs only the corridor family
  should say so, so the table stays honest about coverage.
- optionally, the report JSON itself under your PR for reproducibility.

## Requirements

- **No planner is needed at audit time.** Auditing uses the released
  planner-verified labels; only regenerating labels for a *new* obstacle family calls
  the planner (`relabel/`), and that is not part of a leaderboard submission.
- Report on the **Novel** split for the headline numbers, consistent with the paper;
  you may additionally report Seen and Similar.
- A scene-blind model scores chance on all three metrics by construction, so a row
  near 0.5 CF-pair is the expected result for a pose shortcut, not a bug. The point of
  the leaderboard is to surface the models that read the obstacle.

See [docs/leaderboard.md](../docs/leaderboard.md) for the current standings.
