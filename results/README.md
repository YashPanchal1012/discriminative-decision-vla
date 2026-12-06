# Results

This folder holds the runs and labelled rows behind the numbers in log.md and the report. Any folder with a `runs/` folder inside can be scored with `summarize`:

```bash
python -m ddvla.evaluation.summarize --results-dir results/offline/ch60_18tasks --group-by setup
python -m ddvla.evaluation.summarize --results-dir results/offline/ch60_18tasks --group-by setup --per-episode
```

Scoring writes `summary.csv` and `summary.tex` into the folder it reads.

## What is where

| Folder | What it holds | In git |
|---|---|---|
| `runs/` | Live runs with the VLM on Colab, one folder per run with `run.json` and `events.jsonl` | yes |
| `offline/` | Laptop runs with the mock VLM and color grounding from the Challenge 59 and 60 comparisons | yes, except `*.log` |
| `eval/decisions.jsonl` | Step-mode decisions from the `runs/20261125_165112` benchmark, labelled by `label_decisions.py` | yes |
| `eval/laya/` | Labelled real states and the predictions of every Laya checkpoint | yes, except `logs/` |
| `eval/ch62/` | Labels from the Challenge 62 smoke runs in `runs/20261129_*` | yes |
| `train/` | Synthetic training and test rows | no |
| `summary.csv`, `summary.tex` | The last `summarize` over `runs/` | yes |

## Offline comparisons

The mock VLM plans from the instruction text and color grounding finds the cubes, so these runs need no GPU server. The 7 scenes are seeds 7 and 11 with three instructions cycled. The 18 tasks are seeds 1, 2 and 3 with six cube placements each.

| Folder | log.md | Result |
|---|---|---|
| `offline/ch59_7scenes` | Challenge 59 | A 3 of 7 with 2 false successes, C 5 of 7, D 4 of 7 |
| `offline/ch60_18tasks_before_pads` | Challenge 60 | Before the jaw pads: A 13 of 18 with 2 false successes, D 10 of 18 with 4 |
| `offline/ch60_18tasks` | Challenge 60 | After the pads: A 15, C 16 and D 16 of 18, no false successes |
| `offline/ch60_7scenes` | Challenge 60 | 5 of 7 for each setup, one of D's successes false |
| `offline/ch60_hold_test` | Challenge 60 | Terminal output of the 400-step hold test, local only |

Setup C in `ch59_7scenes` used the 3,000-row checkpoint of Challenge 59, which its runs name `<tmp>/laya2/ckpt`. Setup C in the Challenge 60 folders used `checkpoints/laya-moves`, the model published as `yashpanchal1012/so101-laya-moves`.

These runs record commit `2db06c6` with uncommitted changes, because the `ddvla` package they ran was not committed until `511ac7f` later on Nov 29. They ran before the placement refusal of Challenge 63.

## Laya

`eval/laya/real_states_174.jsonl` holds the setup D decisions of Challenge 59 and `real_states_521.jsonl` those of Challenge 60 after the gripper fix, each labelled by the rule. `predictions/` has one file per checkpoint and row set with the expected and chosen move for every row, so accuracy can be recounted without a GPU.

| Checkpoint | Synthetic test rows, 900 | Real states |
|---|---|---|
| `ch59_2k_rows`, first fine-tune | 788, 87.6% | 147 of 174, 84.5% |
| `ch59_3k_rows`, after the MOVE_UP fix | 863, 95.9% | 163 of 174, 93.7% |
| `ch60_fresh`, retrained from the published model | 799, 88.8% | 465 of 521, 89.3% |
| `ch60_final`, `checkpoints/laya-moves` | 878, 97.6% | 506 of 521, 97.1% |

Each checkpoint was scored on the test rows of its own training round. The Challenge 60 rows are `train/moves_synth.jsonl` and `train/moves_synth_test.jsonl`, and the Challenge 59 rows are in `train/ch59_2k_rows/` and `train/ch59_3k_rows/`. log.md gives the fresh retrain 89.0%, which is the fine-tuning tool's own evaluation, while `score_laya` counts 88.8%.

The fine-tuning logs in `eval/laya/logs/` also score untrained Laya on the same test rows, in their Before column: 19.8%, 22.3% and 23.8% for the three rounds. The zero-shot figure in log.md Challenge 59, 35 of 180 rows, has no saved output.

## Saved paths

The files in `offline/`, `eval/laya/`, `eval/ch62/` and `train/ch59_*` were copied on 2026-12-05 from temporary folders that a cleanup could delete. The run files in `offline/` named those folders by full path, including the Windows user name, so that part of each path now reads `<tmp>/`. Nothing else in them was changed, and every other copied file is byte for byte the same as its source.
