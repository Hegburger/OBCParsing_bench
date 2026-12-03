# Evaluation protocol 1.1

## Inputs

Ground truth lives in `data/GT/*_gt.json`. The file stem before `_gt` is the page ID and matches a file in `data/image/`. Each annotation has a label, a transcription, and four polygon corners. The included files mix pixels and percentages, with units recorded per file in [coordinate_units.json](../data/GT/coordinate_units.json). The loader converts percentage coordinates to pixels and uses axis-aligned bounds. For a custom dataset, set `--gt-coordinates pixels` or `--gt-coordinates percent`, or provide the same per-file map. A folder without a map defaults to the legacy heuristic in auto mode. Preserve the original page dimensions when exporting predictions.

The CLI accepts saved JSON via `--model-dir` and an adapter name via `--model`. Supported adapters are `paddle_ocr`, `paddle_ocr_vl`, and `gemini`. Use `<page-id>.json` for new prediction files. The bundled PaddleOCR-VL exports use the source image name and a model suffix.

The `gemini` adapter accepts the following structured format. It can also read JSON enclosed in a Markdown code block. Any system can emit this schema.

```json
{
  "regions": [
    {"bbox": [100, 140, 340, 180], "label": "text", "transcription": "甲骨文字"},
    {"bbox": [350, 140, 390, 180], "label": "liding", "transcription": "⿰日月"},
    {"bbox": [400, 140, 450, 180], "label": "oracle"}
  ]
}
```

Boxes are `[left, top, right, bottom]` in pixels. To support another raw output format, implement [`ModelAdapter`](../benchmark/adapters/base.py) and register it in [`run_benchmark.py`](../run_benchmark.py). The public Python API also accepts dictionaries of `ImageAnnotation` records directly via `evaluate_dataset`.

## Scoring

1. **Detection.** Hungarian assignment matches regions one to one. Eligibility uses intersection over union (IoU), with default threshold 0.5, then containment with threshold 0.7, then a center-distance fallback for boxes smaller than 100 px². Overall detection uses class-agnostic assignment. Per-class detection uses a separate assignment within each class.
2. **Classification.** The class-agnostic assignment supplies the region pairs for label accuracy and the confusion counts.
3. **Recognition.** For text, the error is Levenshtein distance divided by the longer string length. When the prediction is longer, the evaluator picks the lowest-error window of reference length. This bounded, substring-based measure differs from conventional corpus CER (total edits divided by reference length). IDS recognition combines normalized string edit distance with normalized Zhang–Shasha tree edit distance when the IDS strings parse. Coverage matching may score an otherwise unmatched text or liding annotation against a same-label prediction when at least half of its area is covered. Coverage pairs do not increase detection recall.
4. **Composite.** Text and liding each contribute detection F1 multiplied by one minus recognition error. Oracle and picture contribute detection F1. The contributions are weighted 0.35, 0.40, 0.15, and 0.10, respectively. The weighted sum is multiplied by classification accuracy.

## Reporting

- **Detection.** The CLI reports micro precision, recall, and F1 from counts pooled over evaluated pages. JSON includes `num_gt`, `num_pred`, and `num_matched` per class and overall. Precision is undefined without predictions, recall without reference regions, and F1 when both counts are zero. Those fields are represented by `null` in JSON.
- **Recognition.** Report the number of scored regions, eligible reference regions with nonempty transcriptions, and their ratio alongside the mean error. The mean averages pages with scored pairs, with equal weight per page. An unscored label reports `null`.
- **Legacy comparability.** JSON retains the earlier page means and composite. These scores count a class absent from both annotation and prediction as F1 = 1 on that page. The composite also retains the original recognition fallback. Use micro metrics to assess detection on rare classes.
- **Completeness.** Saved prediction runs require all pages by default. Use an explicit empty output for a page with no detections. The `--allow-missing` flag enables subset analysis, with missing pages logged and excluded from metrics. Report `num_evaluated / num_images` when comparing outputs.

The report records the protocol version, coordinate mode, adapter, and evaluation configuration. See the [configuration defaults](../benchmark/config.py) and [evaluator](../benchmark/evaluator.py).

## Interpreting results

Block-level and character-level predictions may differ in granularity. Coverage scores can credit transcription within a block even when one-to-one detection recall is low. Several IDS descriptions can represent the same character, and tree distance only compares the submitted structures. The nine-page snapshot is a small evaluation set. The saved reports illustrate the protocol and are unsuitable for ranking model families.

The [PaddleOCR-VL-1.5 report](../reports/paddleocr-vl-1.5.json) covers the nine included pages. Earlier reports in [reports/archive](../reports/archive/) were retained for reference.

## Rebuild the illustrations and annotations

The README figure uses the existing `jietu1` and `jietu2` pages and their ground-truth boxes.

```bash
python -m pip install "Pillow>=10.1"
python -m scripts.make_readme_figure
```

To convert a Label Studio export, write the converted files to a staging directory before comparing them with the checked-in ground truth.

```bash
python data/GT/process.py export.json --image-dir data/image --output-dir runs/converted-gt
```
