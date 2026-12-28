"""Streamlit UI for batch dataset evaluation with built-in + extra directory support."""
from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from src.analysis_service import AnalysisSelection, AnalysisService
from src.preprocessing.image_loader import ImageLoader
from src.verdict import VerdictService


EVAL_ROOT = "data/eval"
DEFAULT_AUTHENTIC = f"{EVAL_ROOT}/authentic"
DEFAULT_TAMPERED = f"{EVAL_ROOT}/tampered"
DEFAULT_RESAVED = f"{EVAL_ROOT}/resaved"
DEFAULT_CASIA_V2 = f"{EVAL_ROOT}/casia_v2"

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


def _is_tampered(label: str | None) -> bool:
    return bool(label) and "tamper" in label.lower()


def _list_images(folder: str | Path) -> list[Path]:
    p = Path(folder)
    if not p.is_dir():
        return []
    files: list[Path] = []
    for pattern in IMAGE_EXTS:
        files.extend(sorted(p.glob(pattern)))
    return files


def _discover_casia_v2(root: str | Path) -> list[tuple[Path, str, str]]:
    root_p = Path(root)
    if not root_p.is_dir():
        return []

    authentic_candidates = [
        root_p / "CASIA2" / "Au",
        root_p / "Au",
        root_p / "au",
        root_p / "authentic",
        root_p / "Authentic",
    ]
    tampered_candidates = [
        root_p / "CASIA2" / "Tp",
        root_p / "Tp",
        root_p / "tp",
        root_p / "tampered",
        root_p / "Tampered",
    ]

    found: list[tuple[Path, str, str]] = []
    auth_dir = next((p for p in authentic_candidates if p.is_dir()), None)
    tamp_dir = next((p for p in tampered_candidates if p.is_dir()), None)

    if auth_dir:
        found.append((auth_dir, "casia_authentic", "Authentic"))
    if tamp_dir:
        found.append((tamp_dir, "casia_tampered", "Tampered"))

    if found:
        return found

    for p in root_p.rglob("*"):
        if p.is_dir():
            name = p.name.lower()
            if name == "au":
                found.append((p, "casia_authentic", "Authentic"))
            elif name == "tp":
                found.append((p, "casia_tampered", "Tampered"))
    return found


def _metric_cards(items: list[tuple[str, str, bool]]) -> None:
    cards = []
    for label, value, warn in items:
        cls = "is-danger" if warn else "is-success"
        cards.append(
            f"<div class='ifds-result-card {cls}' style='padding:0.75rem 1rem;'>"
            f"<div class='ifds-card-topline'><span>{html.escape(label)}</span></div>"
            f"<div class='ifds-card-verdict' style='font-size:1.35rem;'>{html.escape(value)}</div>"
            f"</div>"
        )
    st.markdown(
        f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:0.75rem;margin:0.5rem 0 1rem 0;'>"
        f"{''.join(cards)}</div>",
        unsafe_allow_html=True,
    )


def _compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y_true, y_pred = [], []
    for r in rows:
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

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "total": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def render_evaluation_panel(selection: AnalysisSelection) -> None:
    st.subheader("Batch Evaluation (Dataset Testing)")
    st.caption(
        "Select which dataset folders to include. Built-in folders under data/eval/ are "
        "auto-detected, and you can add one extra custom directory below."
    )

    st.markdown("### Included dataset folders")

    with st.expander("Built-in folders (data/eval/)", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            inc_authentic = st.checkbox(
                f"Authentic  ({DEFAULT_AUTHENTIC})", value=True, key="inc_auth"
            )
            inc_tampered = st.checkbox(
                f"Tampered  ({DEFAULT_TAMPERED})", value=True, key="inc_tamp"
            )
        with c2:
            inc_resaved = st.checkbox(
                f"Resaved  ({DEFAULT_RESAVED})", value=True, key="inc_resave"
            )
            inc_casia = st.checkbox(
                f"CASIA v2  ({DEFAULT_CASIA_V2} → auto Au/Tp)", value=True, key="inc_casia"
            )

    st.markdown("### Add one more directory (optional)")
    with st.expander("Extra directory", expanded=False):
        c3, c4 = st.columns([3, 1])
        with c3:
            extra_path = st.text_input(
                "Directory path",
                value=st.session_state.get("eval_extra_path", ""),
                key="eval_extra_path_input",
                placeholder="e.g. /path/to/your/tampered_set",
            )
        with c4:
            extra_label = st.selectbox(
                "Ground-truth label",
                options=["Authentic", "Tampered"],
                index=1,
                key="eval_extra_label",
            )
        use_extra = st.checkbox(
            "Include this extra directory", value=bool(extra_path.strip()), key="use_extra_dir"
        )
        st.session_state["eval_extra_path"] = extra_path.strip()

    sources: list[tuple[Path, str, str]] = []

    if inc_authentic:
        sources.append((Path(DEFAULT_AUTHENTIC), "authentic", "Authentic"))
    if inc_tampered:
        sources.append((Path(DEFAULT_TAMPERED), "tampered", "Tampered"))
    if inc_resaved:
        sources.append((Path(DEFAULT_RESAVED), "resaved", "Authentic"))
    if inc_casia:
        sources.extend(_discover_casia_v2(DEFAULT_CASIA_V2))

    extra_dir = Path(extra_path.strip()) if extra_path.strip() else None
    if use_extra and extra_dir and extra_dir.is_dir():
        sources.append((extra_dir, "extra", extra_label))

    source_info: list[dict[str, Any]] = []
    total_images = 0
    for folder, cls_name, true_label in sources:
        files = _list_images(folder)
        source_info.append({
            "folder": folder,
            "class": cls_name,
            "label": true_label,
            "count": len(files),
            "files": files,
        })
        total_images += len(files)

    _metric_cards(
        [
            ("Included sources", str(len([s for s in source_info if s["count"] > 0])), False),
            ("Total images", str(total_images), total_images == 0),
            (
                "Authentic images",
                str(sum(s["count"] for s in source_info if s["label"] == "Authentic")),
                False,
            ),
            (
                "Tampered images",
                str(sum(s["count"] for s in source_info if s["label"] == "Tampered")),
                False,
            ),
        ]
    )

    if total_images == 0:
        st.warning(
            "No images found in the selected folders. Check that the folders exist and contain images."
        )
        return

    c1, c2 = st.columns([1, 2])
    with c1:
        n_per_source = st.number_input(
            "Max images per source folder",
            min_value=1,
            max_value=2000,
            value=20,
            step=5,
            help="Caps how many images are taken from each folder to keep runs fast.",
        )
    with c2:
        fast_mode = st.checkbox(
            "Fast mode (skip AI models: Xception / EfficientNet)",
            value=True,
            help="Disable AI models for much faster CPU runs. Use full mode for thesis numbers.",
        )

    src_rows = []
    for s in source_info:
        if s["count"] > 0:
            src_rows.append({
                "Source": s["class"],
                "Folder": str(s["folder"]),
                "Label": s["label"],
                "Available": s["count"],
                "Will take": min(s["count"], int(n_per_source)),
            })
    if src_rows:
        st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)

    run_btn = st.button("Run Batch Evaluation", type="primary", use_container_width=True)

    if run_btn:
        tasks: list[tuple[str, str, str]] = []
        for s in source_info:
            if s["count"] == 0:
                continue
            for p in s["files"][: int(n_per_source)]:
                tasks.append((str(p), s["class"], s["label"]))

        if not tasks:
            st.warning("No images selected for evaluation.")
            return

        sel = AnalysisSelection(
            run_sift=selection.run_sift,
            run_surf=False,
            run_akaze=selection.run_akaze,
            run_orb=selection.run_orb,
            run_xception=(False if fast_mode else selection.run_xception),
            run_efficientnet=(False if fast_mode else selection.run_efficientnet),
            run_gradcam=False,
            run_ela=selection.run_ela,
            run_sobel_hist=False,
            run_claim_photo=False,
        )

        service = AnalysisService()
        progress = st.progress(0, text="Starting batch evaluation...")
        status = st.empty()
        rows: list[dict[str, Any]] = []
        t0 = time.time()

        for idx, (path, cls_name, true_label) in enumerate(tasks, start=1):
            status.text(f"[{idx}/{len(tasks)}] {cls_name}: {Path(path).name}")
            try:
                data = Path(path).read_bytes()
                image, _meta = ImageLoader.load_from_bytes(data, Path(path).name)
                bundle = service.run(image, sel)
                results = AnalysisService.to_dict(bundle)
                verdict = VerdictService.evaluate(results)
                rows.append({
                    "filename": Path(path).name,
                    "true_class": cls_name,
                    "true_label": true_label,
                    "predicted": verdict.label,
                    "score": round(float(verdict.score), 4),
                    "error": "",
                    "path": path,
                })
            except Exception as exc:
                rows.append({
                    "filename": Path(path).name,
                    "true_class": cls_name,
                    "true_label": true_label,
                    "predicted": None,
                    "score": "",
                    "error": str(exc)[:160],
                    "path": path,
                })
            progress.progress(idx / len(tasks), text=f"Evaluated {idx}/{len(tasks)} images")

        elapsed = time.time() - t0
        progress.empty()
        status.empty()

        metrics = _compute_metrics(rows)
        st.session_state["batch_eval"] = {
            "rows": rows,
            "metrics": metrics,
            "elapsed": elapsed,
            "fast_mode": fast_mode,
            "sources": src_rows,
        }

    saved = st.session_state.get("batch_eval")
    if not saved:
        st.info("Press **Run Batch Evaluation** to generate metrics from the selected folders.")
        return

    rows = saved["rows"]
    metrics = saved["metrics"]
    elapsed = saved["elapsed"]

    st.markdown(
        f"**Finished in {elapsed:.1f}s** for **{len(rows)} images** "
        f"({'fast mode' if saved['fast_mode'] else 'with AI models'})."
    )

    _metric_cards(
        [
            ("Accuracy", f"{metrics['accuracy'] * 100:.1f}%", metrics["accuracy"] < 0.7),
            ("Precision", f"{metrics['precision'] * 100:.1f}%", metrics["precision"] < 0.7),
            ("Recall", f"{metrics['recall'] * 100:.1f}%", metrics["recall"] < 0.7),
            ("F1-score", f"{metrics['f1'] * 100:.1f}%", metrics["f1"] < 0.7),
        ]
    )

    st.markdown("**Confusion Matrix (Tampered = positive)**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("TP (caught)", metrics["tp"])
    m2.metric("TN (correct authentic)", metrics["tn"])
    m3.metric("FP (false alarm)", metrics["fp"])
    m4.metric("FN (missed forgery)", metrics["fn"])

    class_names = sorted({r["true_class"] for r in rows if r["predicted"]})
    per_class_rows = []
    for cls_name in class_names:
        subset = [r for r in rows if r["true_class"] == cls_name and r["predicted"]]
        if not subset:
            continue
        n_tam = sum(1 for r in subset if _is_tampered(r["predicted"]))
        per_class_rows.append({
            "Source/Class": cls_name,
            "Total": len(subset),
            "Predicted Tampered": n_tam,
            "Predicted Authentic / Other": len(subset) - n_tam,
            "Tamper Rate": f"{n_tam / len(subset) * 100:.1f}%",
        })

    if per_class_rows:
        st.markdown("**Per-source / per-class predictions**")
        st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True, hide_index=True)

    fps = [r for r in rows if r["true_label"] == "Authentic" and _is_tampered(r["predicted"])]
    fns = [r for r in rows if r["true_label"] == "Tampered" and not _is_tampered(r["predicted"])]
    if fps or fns:
        st.markdown("**Misclassified examples**")
        col_fp, col_fn = st.columns(2)
        with col_fp:
            st.caption(f"False Positives (clean flagged as Tampered): {len(fps)}")
            for r in fps[:4]:
                img = cv2.imread(r["path"])
                if img is not None:
                    st.image(
                        cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        caption=f"{r['filename']} — pred={r['predicted']} ({r['score']})",
                        use_column_width=True,
                    )
        with col_fn:
            st.caption(f"False Negatives (tampered called Authentic): {len(fns)}")
            for r in fns[:4]:
                img = cv2.imread(r["path"])
                if img is not None:
                    st.image(
                        cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        caption=f"{r['filename']} — pred={r['predicted']} ({r['score']})",
                        use_column_width=True,
                    )

    df = pd.DataFrame([
        {
            "filename": r["filename"],
            "true_class": r["true_class"],
            "true_label": r["true_label"],
            "predicted": r["predicted"],
            "score": r["score"],
            "error": r["error"],
        }
        for r in rows
    ])
    st.download_button(
        "Download evaluation CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="ifds_eval_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
