# OrthoLaneMark: Lane-Marking Detection Benchmark

Code and results for comparing lane-marking detection methods on orthographic pavement images. OrthoLaneMark evaluates whether left and right markings are present, how accurately their lane-facing inner boundaries are located, and how detection errors affect lane and wheelpath regions used in pavement distress measurement.

This repository accompanies the paper:

> **Presence-Aware Benchmarking of Lane-Marking Detection Methods for Pavement Distress Measurement**
>
> Haolin Wang, Shiwei Luo, Zhongyu Yang, and Yi-Chang J. Tsai
>
> Georgia Institute of Technology
>
> **Under revision at the ASCE Journal of Computing in Civil Engineering (JCCE).**

![Four equally sized annotation examples: both present, left-only, right-only, and none.](assets/annotation_examples.png)

**OrthoLaneMark annotation examples.** Present markings are annotated along their lane-facing inner edges; absent markings use the corresponding image edge for region evaluation. Symbols distinguish curves and do not represent annotation points.

This is release **2.0.0**, accompanying the revised paper. It uses OrthoLaneMark dataset Version 2.0.0 and checkpoint Version 2.0.0. See [CHANGELOG.md](CHANGELOG.md).

## Benchmark overview

- **Nine methods:** Canny–Hough, LSD, Steger ridge, U-Net, SCNN, UFLDv2, PolyLaneNet, LaneATT, and CLRNet.
- **5,000 annotated orthographic pavement images** from 19 surveyed road sections on 14 routes, with paired intensity and range images in PNG format.
- **Fixed splits:** 2,260 training, 522 validation, 843 seen-route test, and 1,235 unseen-route test images; 140 images removed by buffering. Four whole routes are held out as the unseen-route test set.
- **Evaluation:** marking presence, inner-boundary localization, Gated Region Accuracy (GRA), and wheelpath-region disagreement.
- **Records:** selected configurations, per-image scores, and selection records in this repository; the 18 selected checkpoints (six learning-based methods × three seeds) in a separate companion package.

All methods use only the intensity images as input. On the seen routes, the training, validation, and test images are contiguous blocks within each section, separated by buffer zones; the unseen routes were used only for testing. The paper describes the methods, their adaptation to orthographic pavement imagery, and the evaluation framework; the [implementation notes](provenance/README.md) map them to the files of this repository.

## Results

Test GRA awards travel-lane region-overlap credit only when marking presence is correctly identified on both sides; higher is better. Learning-based methods: mean ± population standard deviation over three runs (seeds 0, 1, and 2); traditional methods are deterministic. Ranks are within each test set (Table 5 of the paper).

| Method | Seen-route test GRA | Rank | Unseen-route test GRA | Rank |
|---|---:|---:|---:|---:|
| CLRNet | **0.945 ± 0.010** | 1 | **0.935 ± 0.005** | 1 |
| PolyLaneNet | 0.944 ± 0.005 | 2 | 0.931 ± 0.011 | 2 |
| SCNN | 0.934 ± 0.009 | 3 | 0.929 ± 0.001 | 3 |
| LaneATT | 0.925 ± 0.011 | 4 | 0.913 ± 0.004 | 4 |
| UFLDv2 | 0.882 ± 0.018 | 5 | 0.871 ± 0.022 | 5 |
| U-Net | 0.828 ± 0.006 | 6 | 0.818 ± 0.015 | 6 |
| LSD | 0.743 | 7 | 0.737 | 7 |
| Steger ridge | 0.609 | 8 | 0.553 | 9 |
| Canny–Hough | 0.561 | 9 | 0.670 | 8 |

The quick-start command below reconstructs these values and the per-run presence, localization, and wheelpath summaries from the saved results.

## Repository structure

```text
ortholanemark-benchmark/
├── README.md                    # Overview and quick start
├── CHANGELOG.md                 # File-level changes between releases
├── LICENSE                      # MIT license for benchmark-authored code
├── THIRD_PARTY_NOTICES.md        # License scope and upstream attributions
├── CITATION.cff                 # Software citation metadata
├── ortholanemark/               # Nine methods, data readers, evaluators, and retraining code
├── configs/                     # Selected learning and traditional configurations; run list
├── artifacts/                   # Saved scores, selection records, selection sensitivity, and latency
├── tools/                       # Evaluation and verification commands
├── verification/                # Reference summaries and verification records
├── provenance/                  # Implementation notes, metadata, and hash manifests
├── LICENSES/                    # Retained third-party component licenses
└── assets/                      # README figure
```

## Installation and quick start

Run commands from the repository root. Dependencies are listed in [requirements-verification.txt](requirements-verification.txt) and [requirements-models.txt](requirements-models.txt). To reconstruct the reported values, install the verification dependencies:

```sh
python -m pip install -r requirements-verification.txt
python tools/rebuild_tables.py --output work/reconstructed_tables.json
```

This writes JSON and CSV summaries for both test sets under `work/`, prints the GRA values above, and verifies the learning-method summaries against `artifacts/learning_summary.json` at an absolute tolerance of `1e-12`. It needs no dataset, GPU, or checkpoints.

Check package integrity, source hashes, and retained attribution notices:

```sh
python tools/release_preflight.py
```

Check evaluation geometry with synthetic inputs:

```sh
python tools/run_synthetic_checks.py
python tools/check_edge_cases.py
```

These checks reproduce saved results and verify evaluation behavior. They do not rerun training or model inference.

## Dataset and checkpoints

The dataset and checkpoint files are distributed as companion packages on Zenodo, separately from this GitHub repository:

| Package | Version and DOI (all versions) | Contents |
|---|---|---|
| **OrthoLaneMark: A Pavement Survey Dataset for Lane-Marking Detection** | 2.0.0, [10.5281/zenodo.23003579](https://doi.org/10.5281/zenodo.23003579) | 5,000 intensity/range PNG pairs, inner-boundary annotations, per-image table, and fixed splits |
| **OrthoLaneMark Benchmark: Trained Model Checkpoints** | 2.0.0, [10.5281/zenodo.23005229](https://doi.org/10.5281/zenodo.23005229) | 18 checkpoints (six learning-based methods × three seeds) and their configurations; `best_gra.pth` is the selected checkpoint evaluated in the paper |

For commands that use the companions, arrange the folders as follows. A GitHub clone can be renamed to `repository/` locally.

```text
OrthoLaneMark/
├── repository/
├── dataset/
└── checkpoints/
```

The companion dataset's `README.md` describes its files and annotations.

## Saved results

Each learning run (`artifacts/learning/<run>/`) and traditional method (`artifacts/traditional/<method>/`) has one folder per test set (`test_seen`, `test_unseen`) with `report_tuned.json` (per-image presence, IoU, GRA, and localization errors), `wheelpath.json`, `threshold_grid.json`, and `row_cases.npz`. Learning runs also keep their training `history.json`; traditional methods keep their validation-search records. `artifacts/selection_lock.json` records the selected epochs, thresholds, and checkpoint hashes; `artifacts/latency/latency_final.csv` gives the latency values of Table 5; `artifacts/sensitivity/` gives the rank of each method on each test set under the joint selection and when checkpoints are selected under the training-time presence rules. Image and section identifiers match the companion dataset.

`row_cases.npz` (load with `numpy.load(..., allow_pickle=False)`) codes each row of each side: 0 predicted absent, 1 predicted present without a fitted curve, 2 curve outside the image at that row, 3 valid coordinate.

## Using the models

Install the additional dependencies and resolve the companion manifest for the model dataset readers:

```sh
python -m pip install -r requirements-models.txt
python tools/prepare_manifest.py --dataset-root ../dataset --manifest ../dataset/annotations/splits.json --output work/manifest_resolved.json
```

The resolved manifest contains paths for your machine; the shared manifest remains portable. Select a PyTorch build appropriate for your device.

Construct a model adapter with its method name and checkpoint path:

```python
from ortholanemark.literature import build_method

model = build_method(
    "clrnet",
    ckpt_path="../checkpoints/weights/clrnet_seed0/best_gra.pth",
    device="cpu",
)
```

Without `ckpt_path`, learning adapters look for seed 0 under the repository's `weights/` first, then under the sibling `checkpoints/weights/` folder. Supply a path to select another seed. Call `model.predict_image(grayscale_array)` for row-wise boundaries (`pred_x_L`, `pred_x_R`), confidence scores, and native presence decisions.

For the paper's presence decisions, classify a side as present when its confidence meets or exceeds the run's presence threshold (`final_side_threshold` in [run_manifest.json](provenance/run_manifest.json)), applied to the left and right sides separately. Do not substitute the native adapter decisions. Selected settings are in [learning configurations](configs/learning/) and `configs/traditional/*_effective.json`. The LaneATT anchor-frequency tensors are included in its source directory.

## Reproducing the paper

Training and evaluation follow [configs/run_list.txt](configs/run_list.txt). Training and selection never read the test lists: write a manifest with the training and validation splits only.

```sh
python tools/prepare_manifest.py --dataset-root ../dataset --manifest ../dataset/annotations/splits.json --splits train val --output work/manifest_trainval.json
python -m ortholanemark.literature.<method>.train --manifest work/manifest_trainval.json --save_dir work/runs/<run> --seed <seed> [arguments from configs/run_list.txt]
python -m ortholanemark.retrain.traditional_search --method <method> --manifest work/manifest_trainval.json --out work/traditional
python -m ortholanemark.retrain.lock --runs-root work/runs --run-list configs/run_list.txt --trad-root work/traditional --out work/selection_lock.json
python -m ortholanemark.retrain.evaluate --lock work/selection_lock.json --runs-root work/runs --manifest work/manifest_resolved.json --out work/eval
python -m ortholanemark.retrain.latency --lock work/selection_lock.json --runs-root work/runs --manifest work/manifest_resolved.json --out work/latency_run1
python -m ortholanemark.retrain.sensitivity --lock work/selection_lock.json --eval work/eval --out work/sensitivity
```

Each training run writes per-epoch validation outputs, and `selection.py` keeps the selected checkpoint as `best_final.pth` (distributed as `best_gra.pth` in the checkpoint package). `ortholanemark.retrain.evaluate` writes `predictions_test.npz` for each run and test set; `tools/evaluate_saved.py` evaluates such a file against the dataset annotations:

```sh
python tools/evaluate_saved.py --dataset-root ../dataset --manifest ../dataset/annotations/splits.json --split test_seen --predictions work/eval/B/clrnet_seed0/test_seen/predictions_test.npz --output work/clrnet_seed0_test_seen.json
```

Prediction IDs and order must match the manifest split. The paper reports latency as the median of five runs (`tools/latency_five_runs.py` combines five runs of the latency module).

Some or all data, models, or code generated or used during the study are available in this repository and its companion packages; code for the paper's other analyses, including the crack-zoning sensitivity analysis, is not included.

## Citation

Please cite the accompanying paper when using OrthoLaneMark:

```bibtex
@unpublished{wang2026presenceaware,
  author = {Wang, Haolin and Luo, Shiwei and Yang, Zhongyu and Tsai, Yi-Chang J.},
  title  = {Presence-Aware Benchmarking of Lane-Marking Detection Methods for Pavement Distress Measurement},
  year   = {2026},
  note   = {Under revision at the ASCE Journal of Computing in Civil Engineering (JCCE)}
}
```

For the code and saved results, also cite the software release:

```bibtex
@software{wang2026ortholanemark,
  author  = {Wang, Haolin and Luo, Shiwei and Yang, Zhongyu and Tsai, Yi-Chang J.},
  title   = {OrthoLaneMark Benchmark: Code, Results, and Checkpoints},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/THiNK327/ortholanemark-benchmark}
}
```

The paper is the preferred citation in [CITATION.cff](CITATION.cff). Please also acknowledge the original methods described in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

- **Benchmark-authored code and documentation:** [MIT](LICENSE).
- **Saved results in `artifacts/` and `verification/`:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Adapted third-party code:** original licenses and notices retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **README figure and companion dataset:** CC BY 4.0.
- **Companion checkpoints:** CC BY 4.0 for the benchmark authors' contributions; pretrained components retain their applicable terms. See the [license scope](THIRD_PARTY_NOTICES.md#license-scope).

## Contact

- Haolin Wang — [hlwang98@gatech.edu](mailto:hlwang98@gatech.edu)
- Zhongyu Yang (corresponding author) — [zyang398@gatech.edu](mailto:zyang398@gatech.edu)

Haolin Wang and Shiwei Luo contributed equally to this work. The authors thank Raghu Veerareddy for his assistance with data preparation.
