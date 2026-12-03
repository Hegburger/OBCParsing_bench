# Evaluation reports

[`paddleocr-vl-1.5.json`](paddleocr-vl-1.5.json) scores the included PaddleOCR-VL-1.5 predictions with the current evaluator and its default configuration.

| Metric | Result |
| --- | ---: |
| Pages evaluated | 9 / 9 |
| Overall detection micro F1 | 0.3810 |
| Text detection micro F1 | 0.4399 |
| Oracle detection micro F1 | 0.0000 |
| Liding detection micro F1 | 0.0000 |
| Text recognition error / coverage | 0.2301 / 260 of 260 |
| Liding recognition error / coverage | N/A / 0 of 22 |
| Mean matched-region label accuracy | 0.8649 |
| Mean legacy composite | 0.3852 |

The [archive](archive/) holds earlier results and match diagnostics. The previous nine-page report used the legacy page-mean protocol. See the [evaluation protocol](../docs/evaluation.md) for aggregation and score definitions.
