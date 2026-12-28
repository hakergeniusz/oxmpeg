# Conformance regression baselines

HEVC and VP9 conformance sweep baselines are tracked here (issue #370).

Baseline files are generated via `scripts/suite_runner.py --save-snapshot`.

The following files define the baseline test suites:

- `hevc_sweep_files.txt` — List of HEVC conformance test files.
- `vp9_sweep_files.txt` — List of VP9 conformance test files.

The baseline-checking helper script is `baseline_check.py`.
