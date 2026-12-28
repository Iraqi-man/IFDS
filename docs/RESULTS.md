# Evaluation Results

## Dataset
- CASIA v2.0 subset: `authentic` (200), `tampered` (200), `resaved` (50, JPEG Q60)
- Fast baseline run: `n=20` per class (60 images total)
- Full ensemble run: `n=30` per class (90 images total)

## Binary Metrics (Tampered = positive)

| Run | Mode | n/class | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Fast | Classical + ELA | 20 | 0.683 | 0.513 | 1.000 | 0.678 | 20 | 21 | 19 | 0 |
| Full | + Xception & EfficientNet | 30 | 0.889 | 0.778 | 0.933 | 0.848 | 28 | 52 | 8 | 2 |

## Per-Class Predictions

### Fast — Classical + ELA (n=20 per class)
| Class | Total | Predicted Tampered | Predicted Authentic/Other | Tamper Rate |
|---|---|---|---|---|
| authentic | 20 | 15 | 5 | 75.0% |
| tampered | 20 | 20 | 0 | 100.0% |
| resaved | 20 | 4 | 16 | 20.0% |

### Full — Classical + ELA + AI (n=30 per class)
| Class | Total | Predicted Tampered | Predicted Authentic/Other | Tamper Rate |
|---|---|---|---|---|
| authentic | 30 | 6 | 24 | 20.0% |
| tampered | 30 | 28 | 2 | 93.3% |
| resaved | 30 | 2 | 28 | 6.7% |

## Notes
- **Classical + ELA** catches all tampered images (Recall = 1.000), but raises many false alarms on authentic (15/20) and re-saved images (4/20).
- Adding **Xception + EfficientNet** reduces false positives significantly (authentic FP 6/30, resaved FP 2/30) and raises F1 from 0.678 to 0.848.
- `resaved/` tests re-saved authentic images; low Tamper Rate confirms the full ensemble does not confuse JPEG re-saving with malicious tampering.
