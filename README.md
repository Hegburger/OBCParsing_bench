# OBCParsing Bench

A region-level benchmark for parsing Chinese documents that contain oracle bone glyphs, *liding* characters, and illustrations. Score saved predictions from OCR pipelines or multimodal models using a common annotation format.

![Annotated benchmark crops showing text, liding, oracle bone glyphs and illustrations](docs/assets/annotated-pages.png)

*Annotations from two included pages. The outlines show ground-truth regions. An oracle region marks a glyph image. A liding region carries a transcription in ideographic description sequence (IDS) notation.*

## Quick start

Use Python 3.10 or newer. Evaluation and HTML visualization use the Python standard library. The repository includes ground truth and saved PaddleOCR-VL-1.5 predictions.

```bash
python run_benchmark.py --model paddle_ocr_vl --model-dir data/prediction/paddleV1.5 --debug --output runs/paddleocr-vl.json
python visualize_benchmark.py --debug runs/paddleocr-vl.json --output runs/paddleocr-vl.html
```

Open `runs/paddleocr-vl.html` in a browser to inspect region boxes, matches, coverage, and transcription errors. Run `python run_benchmark.py` to try the evaluator with synthetic predictions derived from the annotations.

## What the benchmark measures

| Label | Region | Recognition |
| --- | --- | --- |
| `text` | Transcribed Chinese text | Character edit error |
| `liding` | A character transcribed as IDS | String edit distance and IDS tree edit distance |
| `oracle` | An oracle bone glyph image | Detection only |
| `picture` | A figure or illustration | Detection only |

All four labels contribute to detection metrics. Reports include micro precision, recall, and F1, along with recognition coverage, matched-region label accuracy, and the legacy composite score. See the [evaluation protocol](docs/evaluation.md) for matching, aggregation, input formats, and limits.

## Repository layout

| Path | Contents |
| --- | --- |
| [`benchmark/`](benchmark/) | Matching, metrics, data loading, prediction adapters, and reporting |
| [`data/`](data/) | Page images, ground truth, and saved baseline predictions |
| [`docs/`](docs/) | Evaluation protocol and figures |
| [`reports/`](reports/) | Saved baseline and historical reports |
| [`scripts/`](scripts/) | Figure generation |

The current snapshot has nine annotated pages. An automated agent runner is outside the current implementation. Agent outputs can be evaluated after conversion to the same region schema.
