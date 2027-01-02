# Grounding Data Pipeline: Privacy Notice

## What is collected

### Trajectory logging (`QONTINUI_TRAJECTORY_LOGGER=on`)

When trajectory logging is enabled, the following data is captured for every
GUI action executed during a workflow:

- **Full-resolution screenshots** of the entire primary monitor, taken
  immediately before and after each action.
- **Action metadata**: action type (click, type, scroll, etc.), target
  coordinates, typed text, timestamps, and success/failure status.
- **Target descriptions** (`target_description`), when the logger provides one:
  text naming the element the action was aimed at, such as its label or name.
  This text is stored readably in `grounding.jsonl`.
- **Element bounding boxes** detected by OmniParser (if enabled via
  `QONTINUI_OMNIPARSER_ENABLED=true`), including interactability labels.
- **World State Verifier verdicts** (if the WSM service is reachable),
  including confidence scores and observations.

All data is written to `grounding.jsonl` and the `images/` directory inside
the configured `QONTINUI_EXPORT_DIR`.

### Synthetic capture scripts (`capture_grounding_*.py`)

These are in `qontinui-runner/python-bridge/scripts/` and run only by hand,
against a qontinui-web server. Each writes screenshots, element bounding boxes
and element text to `grounding.jsonl` and `images/`.

- `capture_grounding_static.py` screenshots the **whole primary monitor**, not
  only the browser, so whatever else is visible there is captured too. It reads
  the elements and their labels from UI Bridge.
- `capture_grounding_isolated.py` renders single components. In its default
  `host` mode it saves the page's own render and screenshots the whole monitor
  when that render does not arrive. With `--mode direct` it always screenshots
  the monitor. `--monitor`, or the `QONTINUI_CAPTURE_MONITOR` environment
  variable, picks which (default: the primary; `0` is all of them).
- `capture_grounding_real.py` renders the routes given by `--routes` and stores
  the text of their elements, **including values typed into inputs** other
  than password fields. A secret typed into any other field, and any account or
  user data a route shows, ends up in the dataset. Each record also keeps the
  route's full URL, query string included.

The scripts write to `--output-dir`. Its default is `dataset`,
`dataset-isolated` or `dataset-real` in the current directory; the static and
isolated scripts take `QONTINUI_EXPORT_DIR` instead when it is set.

The real script, and the isolated script in `host` mode, send their captures to
whichever web server the browser tab is on, also when that is another machine.
The server holds recent ones in memory until they are evicted or it restarts.
Its capture routes have no authentication and are off in production builds, so
anyone who can reach a development server can read them.

### Existing training data export (`QONTINUI_EXPORT_TRAINING_DATA=true`)

The pre-existing training export system captures screenshots and action
records during automation runs. See
`qontinui-devtools/state-detection/TRAINING_DATA_SYSTEM.md` for details.

## What is NOT done

- Screenshots are **not scrubbed**, redacted, or anonymised.
- **No personal data pseudonymisation** is applied.
- **No data is transmitted** to external servers unless the user explicitly
  configures a remote export target.
- No attempt is made to detect or mask sensitive content (passwords, PII,
  financial data, etc.) visible on screen.
  The one exception: `capture_grounding_real.py` captures leave out the values
  of password fields.

Pseudonymisation is intentionally omitted — it provides false comfort and is
out of scope for this data pipeline.

## Opt-in only

All data collection mechanisms are strictly opt-in:

| Feature | Activation |
|---|---|
| Trajectory logging | `QONTINUI_TRAJECTORY_LOGGER=on` |
| WSM success labelling (inside trajectory logging) | `QONTINUI_WSM_ENABLED=1` (default when trajectory logging is on) |
| Synthetic capture | Manual run of a `capture_grounding_*.py` script |
| Training data export | `QONTINUI_EXPORT_TRAINING_DATA=true` |

`QONTINUI_WSM_ENABLED` can be set to `0`/`false`/`off`/`no` to skip the
World State Verifier step and force the pixel-diff heuristic. This does
not disable trajectory logging itself — only the source of the
`success_source` label on each record.

**No data collection occurs by default.**

## Data storage

Trajectory logging stores its data locally in the directory specified by
`QONTINUI_EXPORT_DIR` (or the run directory if not set). For the capture
scripts, see above. Users are responsible for:

- Managing filesystem permissions on the export directory.
- Reviewing captured screenshots before sharing or uploading datasets.
- Deleting data when it is no longer needed.

## Disk usage

Trajectory logging writes one PNG screenshot per action. At typical
1920x1080 resolution, each PNG is approximately 1-3 MB. The
`QONTINUI_TRAJECTORY_MAX_RECORDS` environment variable (default: 500)
caps the number of records per session to prevent disk fill.

The `grounding.jsonl` file is rotated at 100 MB.

## Recommendations

- **Do not enable trajectory logging** when working with sensitive data
  visible on screen (credentials, personal information, financial data).
- **Review captured screenshots** before sharing datasets with others.
- **Use filesystem permissions** to restrict access to the export directory.
- **Delete datasets** when they are no longer needed for training.
