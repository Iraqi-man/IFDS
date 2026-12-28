#!/usr/bin/env python3
"""
Batch evaluation of the IFDS forensics pipeline.

Runs AnalysisService + VerdictService over data/eval/{authentic,tampered,resaved}
and reports Accuracy / Precision / Recall / F1 + per-image CSV.

Modes (--mode):
  classical      : SIFT + AKAZE + ORB only
  classical_ela  : Classical + ELA (default; fast, CPU-friendly)
  full           : Classical + ELA + Xception + EfficientNet
Backward-compatible flags: --skip-ai (same as --mode classical_ela)
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis_service import AnalysisSelection, AnalysisService
from src.preprocessing.image_loader import ImageLoader
from src.verdict import VerdictService


CLASSES = [
    ("authentic", "Authentic"),
    ("tampered",  "Tampered"),
    ("resaved",   "Authentic"),
]

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


def _is_tampered(label: str | None) -> bool:
    return bool(label) and "tamper" in label.lower()


def _list_images(folder: str, n: int) -> list[str]:
    found: list[str] = []
    for pattern in IMAGE_EXTS:
        found.extend(glob.glob(os.path.join(folder, pattern)))
    return sorted(set(found))[:n]


def evaluate_folder(folder: str, n: int, selection: AnalysisSelection) -> list[dict]:
    files = _list_images(folder, n)
    service = AnalysisService()
    rows: list[dict] = []

    for p in tqdm(files, desc=os.path.basename(folder), unit="img"):
        try:
            data = Path(p).read_bytes()
            image, _meta = ImageLoader.load_from_bytes(data, os.path.basename(p))
        except Exception as e:
            rows.append({"path": p, "predicted": None, "score": "", "error": f"load: {e}"})
            continue

        try:
            bundle = service.run(image, selection)
            results = AnalysisService.to_dict(bundle)
            verdict = VerdictService.evaluate(results)
            rows.append({
                "path": p,
                "predicted": verdict.label,
                "score": float(verdict.score),
                "error": "",
            })
        except Exception as e:
            rows.append({"path": p, "predicted": None, "score": "", "error": f"run: {e}"})

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="Max images per class")
    ap.add_argument("--data", default="data/eval")
    ap.add_argument("--out", default="tools/eval_results.csv")
    ap.add_argument(
        "--mode",
        choices=["classical", "classical_ela", "full"],
        default=None,
        help="Ablation mode: classical (no ELA/AI), classical_ela (fast), full (+AI)",
    )
    ap.add_argument("--skip-ai", action="store_true", help="Backward-compatible alias for classical_ela")
    ap.add_argument("--no-ela", action="store_true", help="Disable ELA (classical only)")
    ap.add_argument(
        "--classes",
        nargs="+",
        choices=["authentic", "tampered", "resaved"],
        default=["authentic", "tampered", "resaved"],
    )
    args = ap.parse_args()

    # Resolve mode
    if args.mode is None:
        if args.skip_ai or args.no_ela:
            mode = "classical_ela" if args.skip_ai and not args.no_ela else "classical"
        else:
            mode = "full"
    else:
        mode = args.mode

    use_ela = mode in ("classical_ela", "full")
    use_ai = mode == "full"

    selection = AnalysisSelection(
        run_sift=True,
        run_surf=False,
        run_akaze=True,
        run_orb=True,
        run_xception=use_ai,
        run_efficientnet=use_ai,
        run_gradcam=False,
        run_ela=use_ela,
        run_sobel_hist=False,
    )

    all_rows: list[dict] = []
    t0 = time.time()

    for cls_name, true_label in CLASSES:
        if cls_name not in args.classes:
            continue
        folder = os.path.join(args.data, cls_name)
        if not os.path.isdir(folder):
            print(f"[skip] missing folder: {folder}")
            continue
        print(f"\n== Evaluating {cls_name} (true label: {true_label}) ==")
        rows = evaluate_folder(folder, args.n, selection)
        for r in rows:
            r["true_class"] = cls_name
            r["true_label"] = true_label
        all_rows.extend(rows)

    elapsed = time.time() - t0
    print(f"\nMode: {mode} | Total time: {elapsed:.1f}s for {len(all_rows)} images")

    y_true, y_pred = [], []
    for r in all_rows:
        if r["predicted"] is None:
            continue
        y_true.append(1 if r["true_label"] == "Tampered" else 0)
        y_pred.append(1 if _is_tampered(r["predicted"]) else 0)

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print("\n==== Binary metrics (Tampered = positive) ====")
    print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"  Accuracy : {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall   : {recall:.3f}")
    print(f"  F1       : {f1:.3f}")

    print("\n==== Per-class predictions ====")
    for cls_name, _ in CLASSES:
        if cls_name not in args.classes:
            continue
        rows = [r for r in all_rows if r["true_class"] == cls_name and r["predicted"]]
        n = len(rows)
        if n == 0:
            continue
        n_tam = sum(1 for r in rows if _is_tampered(r["predicted"]))
        n_auth = n - n_tam
        print(f"  {cls_name:10s} n={n:3d}  Tampered={n_tam:3d}  Authentic/Other={n_auth:3d}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["path", "true_class", "true_label", "predicted", "score", "error"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nPer-image CSV saved to: {args.out}")


if __name__ == "__main__":
    main()
