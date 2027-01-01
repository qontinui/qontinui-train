# External-app held-out test split

Per-domain evaluation data for the VGA retraining loop (plan §5
milestone (c), §13 v6-retrain-trigger), and the gate a retrained model must
pass.

## Purpose

Each production `target_process` (e.g. `notepad++.exe`, `obs64.exe`) has
its own held-out evaluation set built from **user-confirmed** entries in
the VGA correction log. Scoring a model on it shows how it does in each
application on confirmed answers.

These numbers are for comparison only. Whether a model may ship is decided
by one gate, the shadow evaluation described below.

## How samples are drawn

The loader in `loader.py` reads
`datasets/vga-corrections/corrections.jsonl` (or whatever directory is
passed in — same directory that `CorrectionLogger` writes to) and
includes an entry in the eval set when:

1. It is **not** private (or `include_private=True` is passed — not the
   default).
2. Either:
   - `source == "builder"`, meaning the user confirmed / corrected the
     bbox in the state-machine-builder UI; **or**
   - `test_reserved == true`, meaning the entry was explicitly marked
     as a held-out test sample.
3. The referenced image exists on disk.

Runtime-correction entries (`source == "runtime"`) are **excluded by
default** — those are retraining fuel, not held-out test data.

Samples are bucketed by `target_process`. The loader never mixes
domains.

## Ship gate: shadow evaluation

`shadow_eval.py` (sibling module) is the only ship gate. It takes the
logged calls from `project.vga_shadow_samples` and joins them with
`corrections.jsonl` on the exact `(image_sha, prompt)`. Unlike the split
loader, it uses every correction, whatever its source and private or not:
it only compares against the boxes.

Per domain it checks two numbers:

- **Accuracy on corrected rows.** The corrected box is the right answer.
  The candidate must be at least 5 percentage points above the baseline.
- **Agreement on uncorrected rows.** The right answer is not known, so the
  candidate must point where the baseline did in at least 95 % of them
  (`--min-agreement`). This exposes a candidate that fixes the corrected
  cases and breaks the rest. Up to 20 disagreements per domain are listed
  in the report; correcting them turns them into evidence.

A domain needs 20 rows of each kind (`--min-samples`), otherwise its gate
is `not_enough_evidence`. Corrections the candidate was trained on do not
count, so name its training and validation files with `--trained-on`, or
state `--not-trained-on-corrections`.

Every domain must pass; one cannot make up for another. `--limit` caps the
uncorrected rows of each domain separately, so a busy domain cannot push a
quiet one out of the report. A domain that has corrections but no logged
call in the last 30 days cannot be measured. It does not stop the gate,
and the report names it in `unmeasured_domains`.

| Exit code | Meaning |
|-----------|---------|
| 0 | the gate passed |
| 1 | the gate failed |
| 2 | the evaluation could not be carried out |
| 3 | not enough evidence |

## Running an eval against it

The benchmark is wired into `grounding_eval.py` through
`_BENCHMARK_PATHS` / `BENCHMARK_LOADERS` as
`external_app_<target_process>`. The loader is dynamic: each domain
present in the correction log produces one benchmark name.

```bash
# Shadow evaluation, all domains at once. Does not use the held-out split.
python -m qontinui_train.evaluation.shadow_eval \
    --pg-url "$QONTINUI_PG_URL" \
    --candidate-model qontinui-grounding-v6 \
    --baseline-model qontinui-grounding-v5 \
    --corrections-dir datasets/vga-corrections \
    --trained-on vga-sft/vlm_train.jsonl \
    --trained-on vga-sft/vlm_val.jsonl

# Single domain via grounding_eval:
python -m evaluation.grounding_eval \
    --benchmark external_app_notepad++.exe \
    --baseline-model qontinui-grounding-v5 \
    --finetuned-model qontinui-grounding-v6 \
    --api-base http://localhost:5800/v1
```

(Path note: `grounding_eval.py` lives at `qontinui-train/evaluation/`,
not under the `qontinui_train/` package — the legacy module location
pre-dates the package move. The dynamic loader for
`external_app_<target_process>` is registered from the benchmarks
package at that legacy location.)

## Roadmap inside milestone (c)

- **Phase 1 (this module + exporter):** scaffold, selection rule,
  dynamic loader. No v6 yet. Running the eval against v5 establishes
  the baseline per-domain number.
- **Phase 2:** v6 training run on `vga-sft/` produced by
  `scripts/export_corrections_to_vlm_sft.py`. Compare against the
  baseline numbers recorded in phase 1.
- **Phase 3:** supervisor-managed daemon
  (`qontinui-finetune/scripts/correction_loop_daemon.py`) automates
  retrain + gate enforcement.
