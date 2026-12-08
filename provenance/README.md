# Implementation notes and provenance

These notes map the methods and evaluation of the paper (main text and supplemental Implementation Details) to the files of this repository. The results compare the specified benchmark pipelines, with performance reflecting both model architecture and implementation choices.

## Method adaptations

Input sizes are height × width. Each learning-based method resizes the full image directly to its input size with area interpolation (OpenCV `INTER_AREA`); the intensity image is replicated across three channels. No method rotates, transposes, flips, crops, or pads the images. Reconstructed curves are sampled over the full image height in original-image coordinates; rows where a curve lies outside the image have no valid coordinate.

| Method | Input | Evaluated components and boundary conversion |
|---|---|---|
| Canny–Hough | Original grayscale | OpenCV Canny edge detection (thresholds from the per-image Otsu threshold) and probabilistic Hough transform; Otsu-based intensity filtering, side grouping, near-vertical RANSAC fit, and inner-edge selection; first-degree polynomial. |
| LSD | Original grayscale | OpenCV `LineSegmentDetector` with its default refinement setting, which does not apply the false-detection test of the original algorithm; orientation, segment-length, and cumulative-length filters; the Canny–Hough boundary fitting. |
| Steger ridge | Original grayscale | Gaussian smoothing and Sobel derivatives; scale-normalized bright-ridge response, the larger negated eigenvalue of the Hessian where it is positive, at scales σ = 4, 6, 8, and 12 pixels; responses at or above the 99th percentile, morphological opening; ridge RANSAC fit, shift to the inner edge, first-degree polynomial. Without the original detector's subpixel ridge localization. |
| U-Net | 800 × 320 | U-Net, 64 base channels; row maxima after 9×9 smoothing, quadratic fit (≥5 rows); presence score: fraction of rows with response > 0.3. |
| SCNN | 800 × 320 | Dilated VGG-16-BN with spatial convolution layers; row maxima after 9×9 smoothing, quadratic fit (≥5 rows); sigmoid side-existence score. |
| UFLDv2 | 800 × 320 | ResNet-18; row and column branches trained, evaluated boundaries decoded from the row anchors only; four anchors give a linear fit, five or more a quadratic fit. |
| LaneATT | 360 × 640 | ResNet-34; anchor frequencies `laneatt/anchor_frequencies_v2.pt` for the runs in [run_list.txt](../configs/run_list.txt); non-maximum suppression ([nms_stub.py](../ortholanemark/literature/laneatt/model/nms_stub.py)); two highest-scoring proposals assigned to sides by mean horizontal position; 2–4 valid coordinates give a linear fit, ≥5 a quadratic fit. |
| CLRNet | 320 × 800 | ResNet-18 with FPN, iterative prior refinement; the LaneATT non-maximum suppression, side assignment, and fit rules. |
| PolyLaneNet | 360 × 640 | EfficientNet-B0; cubic polynomial supplied directly; predicted vertical extent not used to shorten the curve. |

Exact rules are in the [method adapters](../ortholanemark/literature/) and the [traditional helper](../ortholanemark/literature/_common.py). The settings that take effect for the traditional methods are in `configs/traditional/*_effective.json`.

Training augmentation: random rotations uniformly sampled between −2° and 2°, applied to the resized image and its annotations; no horizontal flipping; validation and test images are not augmented.

## Selection and evaluation

Learning-based methods were trained for 100 epochs with seeds 0, 1, and 2. For each method and seed, the training epoch (1 to 100) and a presence threshold shared by the left and right sides were selected jointly by validation GRA under the final conversion pipeline; the threshold was varied from 0 to 1 in increments of 0.02, and a side is present when its confidence meets or exceeds the threshold ([selection code](../ortholanemark/retrain/selection.py)). The [selection lock](../artifacts/selection_lock.json) records the selected checkpoints and thresholds and also the selection under the training-time presence rules; [sensitivity](../artifacts/sensitivity/) gives the rank of each method under both. [Run records](run_manifest.json) and [configurations](../configs/learning/) list the selected epoch, threshold, and checkpoint of every run.

Traditional configurations come from the bounded validation search in [traditional_search.py](../ortholanemark/retrain/traditional_search.py) ([records](../artifacts/traditional/)). Boundary MAE is averaged over eligible rows for each side, then across eligible sides within each image, then across images; within-tolerance fractions combine the eligible rows of both sides within each image and use strict `<`. Errors are converted at 4 mm/pixel. Precision, recall, and F1 pool both sides; learning-method standard deviations are population standard deviations.

The [evaluator](../ortholanemark/evaluation/metrics.py) implements the pixel-level conventions: finite boundary positions outside the image are clipped to the nearest edge pixel; each region row includes columns `ceil(left)` through `floor(right)`; a row whose left boundary lies to the right of its right boundary is empty; if both regions are empty, IoU is 1. [Wheelpath evaluation](../ortholanemark/scripts/wheelpath_diagnostic.py) uses one minus the IoU of the predicted and annotation-derived wheelpath regions, without presence gating; two empty wheelpath regions have zero disagreement.

## Environment and timing

Training and GPU latency measurements: Python 3.9.18, PyTorch 2.5.1, CUDA 11.8, and cuDNN 9.1 on an NVIDIA GeForce RTX 4080 (16 GB). Package dependencies are listed in the requirements files; [verification/environment.json](../verification/environment.json) records the environment of the offline verification. UFLDv2's parameter count includes its auxiliary heads.

GPU latency: median over 100 repetitions at batch size 1, including preprocessing and output conversion. CPU latency (traditional methods): mean over the seen-route test images on an Intel i9-13900K with one OpenCV thread. Each value is the median of five runs ([latency module](../ortholanemark/retrain/latency.py), [five-run combination](../tools/latency_five_runs.py), [values](../artifacts/latency/latency_final.csv)).

## Provenance files

- [run_manifest.json](run_manifest.json): the 18 learning runs with configuration, history, and checkpoint paths and SHA-256 hashes.
- [artifact_manifest.json](artifact_manifest.json): SHA-256 and size of every file in `artifacts/`.
- [source_manifest.json](source_manifest.json) and [source_notices.json](source_notices.json): SHA-256 of the distributed source files and the retained third-party attribution prefixes; `python tools/verify_sources.py` checks both.
- [package_checksums.json](package_checksums.json): SHA-256 of every file of the repository; `python tools/verify_integrity.py` checks them.
- [release_metadata.json](release_metadata.json) and [readme_figure.json](readme_figure.json): release metadata and the layout of the README figure.
