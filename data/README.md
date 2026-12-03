# Benchmark data

- `image/` contains the original page images. The filenames identify pages across annotations and predictions.
- `GT/*_gt.json` contains the nine per-page ground-truth files. The original Label Studio export and its conversion script are also in `GT/`.
- `prediction/paddleV1.5/` contains the saved PaddleOCR-VL-1.5 outputs used by the quick start.

Chinese page titles and transcriptions retain their source spelling. See the [evaluation protocol](../docs/evaluation.md) for the coordinate and label conventions.
