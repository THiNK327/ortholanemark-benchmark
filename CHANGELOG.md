# Changelog

## 2.0.0

Release accompanying the revised paper.

- **Added:** `CHANGELOG.md`; `ortholanemark/retrain/`; `ortholanemark/literature/_image_cache.py`; `ortholanemark/literature/laneatt/anchor_frequencies_v2.pt`; `configs/run_list.txt`; `tools/latency_five_runs.py`; `artifacts/selection_lock.json`; `artifacts/sensitivity/`; `artifacts/latency/latency_final.csv`; `artifacts/traditional/search_plan.json`; per-test-set folders `test_seen/` and `test_unseen/` in `artifacts/learning/<run>/` and `artifacts/traditional/<method>/`, each with `report_tuned.json`, `wheelpath.json`, `threshold_grid.json`, and `row_cases.npz`.
- **Removed:** from `artifacts/learning/<run>/`: `audit.json`, `predictions_test.npz`, `raw_test.npz`, `raw_val.npz`, `report_val_tuning.json`, and the run-level `report_tuned.json`, `threshold_grid.json`, and `wheelpath.json`; from `artifacts/traditional/<method>/`: `predictions_test.npz`, `report_test.json`, and `wheelpath.json`; `artifacts/traditional/lsd/validation_selected_uncached.json`; `artifacts/retained_gpu_latency.json`; `artifacts/traditional_table_values.json`; `provenance/checkpoint_metadata_updates.json`; `verification/checkpoint_metadata_scan.json`.
- **Changed:** method source, configurations, saved results, provenance and verification records, and documentation for dataset Version 2.0.0 and checkpoint Version 2.0.0; `tools/evaluate_saved.py` takes `--split` (`test_seen` or `test_unseen`); `tools/prepare_manifest.py` takes `--splits`; panel labels of `assets/annotation_examples.png`.

## 1.0.0

Release accompanying the submitted paper.
