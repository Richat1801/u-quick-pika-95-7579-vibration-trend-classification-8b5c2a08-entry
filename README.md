# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Richat1801/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Richat1801/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify a vibration series and estimate when its baseline changed. A
make.fun entry for the
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty ($20, winner-take-all).

Referral code: `dss38k9p`

## Run

```sh
python3 main.py
```

`main.py` reads one UTF-8 JSON line from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line with
`label` and `onset_time` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3.13 standard library
only, deterministic, no network access at runtime.

## Method

The classifier works on the log amplitudes:

- **Floor separation.** Inactive periods log low floor readings. The
  floor is a low cluster split from the active values by the largest
  log gap (> ln 1.5), requiring the low cluster to be time-interleaved
  with active readings (or a gap > ln 6); gaps with fewer than 5
  readings above are outlier gaps, not a floor.
- **Rules A/B/C first.** Fewer than 15 active readings, or an active
  span under 14 days, or a clear departure only in the last 2-5
  elevated readings less than 7 days old (with no earlier confirmed
  change) -> `insufficient_data`.
- **Glitch removal and smoothing.** Isolated sensor glitches (a point
  deviating from both neighbours while the neighbours agree) are
  dropped; a rolling median (+-4 readings, +-3 days) smooths the log
  series.
- **Spike.** A single elevated run (smoothed peak >= 1.8x baseline,
  raw peak >= 2.2x, run median >= 1.4x) that stands out from any other
  elevated run and returns to baseline is a `spike_recovery`; its onset
  is the run start (or the steepest rise inside a merged run). Short
  runs right after a gap are restart transients, not spikes.
- **Rise vs step.** A two-line breakpoint separates rising from
  flat-step shapes. A rise is a hinge (constant then linear) fitted in
  value space and in log space and averaged -- the two shapes bracket
  the true onset for linear, exponential, accelerating and two-stage
  rises. A step is a two-constant grid search. A change is accepted
  only when its model beats both a constant and a single linear model
  by > 10 BIC points (a step must also be locally sharp); otherwise
  `no_change`.
- **Confirmation.** A change needs >= 6 readings spanning >= 10 days
  before onset and >= 7 readings spanning >= 14 days at/after onset,
  else `insufficient_data`.

All fits are O(N) via prefix sums: a 30,000-reading series classifies
in ~0.3 s, well under the 1.2 s case cap.

## Validation

- Public examples: **8/8 pass** with the kit's reference checker
  (dev-1 sustained_rise onset 39.0 vs reference 42.09; dev-4 step
  74.15 vs 74.09; dev-6 step 51.04 vs 50.99; dev-7 spike 38.99 vs
  38.99).
- Synthetic validation (66 generated series mimicking the brief:
  cycles, two-level oscillation, floor blocks, gaps, glitches, restart
  transients, dense tail bursts): **60/66**. All 66 labels correct;
  the 6 misses are rise-onset estimates outside the +-4-day bracket
  on accelerating / slowing shapes, whose early phase is buried in the
  baseline noise. Step 12/12, spike 12/12, no_change 12/12,
  insufficient_data 18/18.
- Deterministic: two runs on the same input produce byte-identical
  output.
