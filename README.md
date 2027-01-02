# Drift Detector

Watches a regression model's error on a data stream, detects concept drift (ADWIN, Page-Hinkley) and retrains the model on the data after the change.

[![CI](https://github.com/Thush099/drift-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/Thush099/drift-detector/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Rolling error over a 1000-step stream: the static model's error stays high after the drift at step 500, while both adaptive models detect it, retrain and return to low error](docs/screenshot.png)

Use this when observations arrive one at a time and labels follow soon after. To compare two batches of data (a reference set and a production batch), use [drift-tracker](https://github.com/Thush099/drift-tracker) instead.

## Why

When the relationship between inputs and target changes, a model trained once keeps making the old predictions. This project scores every prediction before learning from it, runs a change test on the error, and shows next to a frozen baseline what retraining on detection actually buys.

## Quick start

```bash
git clone https://github.com/Thush099/drift-detector.git
cd drift-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

python main.py          # both detectors on a synthetic stream with drift at step 500
python ui/server.py     # the chart above, at http://127.0.0.1:8126
```

## What happens on the default run

| Model | Drift detected at step | Post-drift MAE | Post-drift MSE |
|---|---:|---:|---:|
| Static baseline | never retrains | 3.9125 | 23.2140 |
| Adaptive, ADWIN | 554 | 0.6050 | 2.8276 |
| Adaptive, Page-Hinkley | 514 | 0.2882 | 0.7778 |

The stream is synthetic (seed 42, abrupt shift of magnitude 3.0 at step 500), so these figures show how the pipeline behaves, not how it would do on your data.

<details>
<summary>Full output of <code>python main.py</code></summary>

```text
INFO src.pipeline: Drift detected at step 554 (adwin): pre_mean=0.1634, post_mean=4.1641, magnitude=4.0007
INFO src.pipeline: Drift detected at step 514 (page_hinkley): pre_mean=0.1634, post_mean=3.7055, magnitude=3.5421
Stream length: 1000 (warmup: 100, evaluated: 900)
Drift point: 500 | Mode: both

Detected Drift Events:
  - step=514  detector=page_hinkley pre_mean=0.1634 post_mean=3.7055 magnitude=3.5421
  - step=554  detector=adwin        pre_mean=0.1634 post_mean=4.1641 magnitude=4.0007

Model Error Comparison (Static Baseline vs. Adaptive Retraining):
  Model                      Overall MAE  Overall MSE   Post-Drift MAE   Post-Drift MSE   Retrains
  -----------------------------------------------------------------------------------------------
  static_baseline                 2.2430      12.9137           3.9125          23.2140          0
  adaptive (adwin)                0.4053       1.5878           0.6050           2.8276          1
  adaptive (page_hinkley)         0.2293       0.4490           0.2882           0.7778          1
```

</details>

## How it works

```mermaid
flowchart LR
    S["Stream of (x, y)"] --> P["Predict y"]
    P --> E["Absolute error"]
    E --> D{"Drift test"}
    D -->|"no change"| U["One SGD update"]
    D -->|"change"| R["Refit on post-drift window"]
    U --> P
    R --> P
```

Design choices:

- **Predict, then learn.** Each point is scored before the model sees its label, so the error is honest for a live stream.
- **Two update modes.** Small `partial_fit` SGD steps between detections; a fresh Ridge fit after one, which recovers faster than waiting for SGD to move the old weights.
- **Only post-drift data is used to retrain.** ADWIN already keeps that window. When it is too short, or for Page-Hinkley, a change-point estimate on the recent errors picks the start.
- **Detectors reset after retraining,** so errors from the old model cannot trigger a second alarm.
- **Page-Hinkley watches for rising error only** inside the pipeline. The detector class itself also supports two-sided and downward tests.

In `both` mode each detector drives its own copy of the model, so the two can be compared side by side.

## CLI

```bash
python main.py --detector page_hinkley --drift-type gradual --data-size 2000 --drift-at 800
```

| Flag | Default | Meaning |
|---|---|---|
| `--detector {adwin,page_hinkley,both}` | `both` | Which test to run |
| `--data-size INT` | `1000` | Stream length (at least 20) |
| `--drift-at INT` | `500` | Step where the concept changes |
| `--shift-magnitude FLOAT` | `3.0` | Size of the change; `0` gives a stationary stream |
| `--drift-type {abrupt,gradual}` | `abrupt` | Step change or linear ramp |
| `--seed INT` | `42` | Stream and model seed |
| `--fail-on {none,drift}` | `none` | `drift` exits `1` if any drift event occurred, for use in scheduled jobs |
| `--drift-events-csv PATH` | off | One row per event: step, detector, pre mean, post mean, magnitude |

## Library

```python
from src.pipeline import DriftDetectorPipeline
from src.utils import generate_concept_drift_stream

X, y = generate_concept_drift_stream(data_size=1000, drift_at=500, seed=42)
result = DriftDetectorPipeline(detector="page_hinkley").run(X, y, drift_at=500)
print([e.step for e in result.events], round(result.adaptive_post_drift_mae, 4))
# [514] 0.2882
```

`run()` takes finite `X` and `y` of equal length, longer than `warmup_size` (default 100), so you can pass your own regression data. Detector thresholds are constructor arguments.

Scale `X` and `y` to roughly unit size first, for example by standardising both with the mean and standard deviation of the warm-up rows. The model does not scale them for you. Its SGD step size is fixed, so large feature values make the weights diverge, and the detector settings are in the units of the error, so a large `y` can raise false alarms.

<details>
<summary>Detector formulas and parameters</summary>

### 1. `ADWINDetector(delta=0.002, min_window=10)`
- Maintains a variable-length sliding window $W$ of scalar prediction errors.
- Evaluates split points $(W_0, W_1)$ with $|W_0|, |W_1| \ge \text{min\_window}$ against the Hoeffding cut criterion:
  $$|\hat{\mu}_0 - \hat{\mu}_1| \ge \epsilon_{\text{cut}}, \quad \epsilon_{\text{cut}} = R \sqrt{\frac{1}{2m} \ln \frac{4}{\delta'}}, \quad m = \frac{n_0 n_1}{n_0 + n_1}, \quad \delta' = \frac{\delta}{\ln n}$$
  where $R = \max(W) - \min(W)$ is the empirical window range.
- Upon detection, drops stale pre-drift subwindows $W_0$ and records pre/post window means.

### 2. `PageHinkleyDetector(delta=0.005, threshold=50.0, alpha=1.0, min_instances=30, mode="both")`
- Tracks the running mean $\bar{x}_t$ and $\alpha$-weighted cumulative deviations:
  $$U_t = \alpha U_{t-1} + (x_t - \bar{x}_t - \delta), \quad PH_t^{\uparrow} = U_t - \min_{0 \le k \le t} U_k$$
  $$L_t = \alpha L_{t-1} + (x_t - \bar{x}_t + \delta), \quad PH_t^{\downarrow} = \max_{0 \le k \le t} L_k - L_t$$
- Supports two-sided (`"both"`) and directional (`"up"`, `"down"`) detection; triggers once `n >= min_instances` and resets accumulators cleanly for the new regime.

### Change-point estimate
`estimate_change_point` rejects non-finite errors and an invalid `min_segment` instead of returning a misleading cut.

</details>

## Limitations

- The CLI and web UI only run the built-in synthetic stream. Your own data goes through the library.
- Regression only, with a linear model. Drift is judged from prediction error, so it needs true labels.
- `X` and `y` must be roughly unit-scaled (see [Library](#library)). Unscaled features can make the adaptive model far worse than the frozen one.
- The ADWIN here keeps a plain window, not the bucketed histogram of the original paper. It checks every split up to 4000 points; beyond that it checks the newest 500 splits and 500 evenly spaced older ones. Memory and time per step still grow with the window.
- The post-drift metrics use the known drift point, which real streams do not give you.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy config.py main.py src
```

## License

MIT, see [LICENSE](LICENSE).
