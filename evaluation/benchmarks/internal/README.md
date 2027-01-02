# Internal grounding benchmark

Canned test set resolved by `grounding_eval.py --benchmark=internal`.

## Resolution

When `--benchmark=internal` is passed, `grounding_eval.py` resolves
`--test-jsonl` to:

```
qontinui-train/evaluation/benchmarks/internal/test.jsonl
```

(Found relative to the `grounding_eval.py` file's parent package — the path
is computed as `Path(__file__).parent / "benchmarks" / "internal" / "test.jsonl"`
so it works regardless of CWD.)

If that file is missing, `--benchmark=internal` errors out with a clear
message rather than silently falling back.

## Expected format

JSONL, one VLM-SFT sample per line. Each line is a JSON object with a
`"messages"` array matching the format produced by `qontinui-train`'s
`grounding_to_vlm.py`:

```jsonc
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "file:///abs/path/to/screenshot.png"},
        {"type": "text",  "text": "Click the primary Button labeled 'Save'"}
      ]
    },
    {
      "role": "assistant",
      "content": "<point>0.523 0.418</point>"
    }
  ]
}
```

Image paths in the test JSONL must resolve on the machine running
`grounding_eval.py`. A `file:///` URI is always absolute (use container paths
when running inside the eval-desktop image). To use a relative image path, write
it as a plain path; it is resolved from the working directory.

## Populating the benchmark

The canonical internal benchmark is a reserved slice of the synthetic grounding
pipeline's held-out `vlm_test.jsonl`. That split holds every pure-static record
(`source` is `static` and there is no `metadata`), every screen that looks like
one of them, and about 10 % of the remaining screens. To populate:

1. Capture screenshots with the `capture_grounding_*.py` scripts in
   `qontinui-runner/python-bridge/scripts/`. Each writes `grounding.jsonl` and
   `images/` to its output directory.
2. Export that directory:

   ```bash
   python -m qontinui_train.export.grounding_to_vlm \
       --input-dir dataset/ --output-dir dataset/vlm_sft/
   ```

3. Copy `dataset/vlm_sft/vlm_test.jsonl` to this directory as `test.jsonl`.
4. Keep the screenshots where the export found them, or copy them to the same
   absolute paths on the evaluating machine: the `file:///` URIs name them.

## Why this file isn't checked in

The test JSONL references ~MB-scale PNG screenshots. Keeping them out of git
avoids repo bloat.
