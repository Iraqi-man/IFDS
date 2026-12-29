# Image Forensics & Evidence Anti-Tampering System

A Python + Streamlit web application that inspects images for signs of forgery or manipulation and produces an explainable evidence report.

Built on top of the **IFDS** (Image Forgery Detection System) framework and extended with:

- **ELA** (Error Level Analysis) with continuous statistics
- **Sobel edge map** and **16-bin RGB color histogram**
- **SHA-256 hashing** and **pixel-wise difference** (Reference A vs Comparison B)
- **AI Forensic Analyst** (Rule-based expert + optional local LLM via Ollama)
- **Claim Photo Integrity v4** (optional AI-generated / phone-image provenance screening)
- **Batch Evaluation workspace** (UI + CLI) with Accuracy / Precision / Recall / F1
- **CASIA v2 dataset integration** (`authentic`, `tampered`, `resaved`, `casia_v2`, + extra custom directory)
- **Bash automation** (`app.sh`) for environment, Git LFS weights, Ollama server, guard model caching, app lifecycle, tests, and evaluation CLI

---

## Table of Contents

1. [What this project does](#1-what-this-project-does)
2. [Why image forensics matters](#2-why-image-forensics-matters)
3. [Feature overview](#3-feature-overview)
4. [System architecture](#4-system-architecture)
5. [Signals explained](#5-signals-explained)
6. [Extensions over upstream IFDS](#6-extensions-over-upstream-ifds)
7. [Requirements](#7-requirements)
8. [Installation](#8-installation)
9. [Running the application](#9-running-the-application)
10. [Using the UI](#10-using-the-ui)
11. [Pair Comparison (A vs B)](#11-pair-comparison-a-vs-b)
12. [AI Forensic Analyst](#12-ai-forensic-analyst)
13. [Batch Evaluation (UI + CLI)](#13-batch-evaluation-ui--cli)
14. [Dataset setup (CASIA v2 + resaved)](#14-dataset-setup-casia-v2--resaved)
15. [Understanding the metrics](#15-understanding-the-metrics)
16. [Project structure](#16-project-structure)
17. [GitHub & Git LFS workflow](#17-github--git-lfs-workflow)
18. [Token & SSH credentials](#18-token--ssh-credentials)
19. [Troubleshooting](#19-troubleshooting)
20. [License & attribution](#20-license--attribution)

---

## 1. What this project does

When a photo is edited — objects added or removed, regions spliced, text inserted, or pixels cloned — the file usually leaves **clues**:

- **Classical feature detectors** (SIFT, SURF, AKAZE, ORB) find duplicated or abnormally matched local features.
- **AI image models** (Xception CNN, EfficientNet CNN) classify whether the image looks forged and can highlight the likely region via Grad-CAM.
- **Claim Photo Integrity v4** screens photos and AI-generated imagery for provenance/integrity signals.
- **ELA (Error Level Analysis)** re-saves the image as JPEG at a known quality and amplifies compression residuals. Edited regions often have different compression history and glow differently.
- **Sobel edge map** and **color histogram** summarize edges and color distribution.
- **SHA-256** is a fingerprint of the file bytes. **Pixel difference** shows *where* two images differ.
- **AI Forensic Analyst** combines all signals into a cautious natural-language summary and recommendation.
- **Batch Evaluation** measures the whole pipeline against labelled folders (authentic, tampered, re-saved) to produce scientific metrics.

**Important framing:** this is a **forensic screening tool**, not an automatic legal verdict. A bright ELA area, a hash mismatch, or a guard-model flag is a clue for the examiner to investigate, not standalone proof of tampering.

---

## 2. Why image forensics matters

Images are used as evidence in journalism, law, insurance, and scientific publication. Tampering can be done with free tools in minutes, and AI-generated or phone-edited images blur provenance further. Detecting manipulation is difficult because edits can be:

- **Copy-move** — cloning one region onto another
- **Splicing** — pasting content from a different image
- **Retouch / text edits** — removing objects or changing numbers/text
- **Re-saving** — compressing or converting a file (does not necessarily mean editing, but changes bytes and hashes)
- **AI-generated / synthetic content** — images generated or heavily altered by AI models

No single method is reliable on its own. A **weighted ensemble** of classical detectors, AI models, guard/provenance screening, and ELA is more useful than any one signal.

---

## 3. Feature overview

### Single-image analysis (Workspace: Image Analysis)
- Upload JPG, PNG, GIF, BMP, TIFF (up to 50 MB)
- Sidebar toggles:
  - **Classical**: SIFT, SURF, AKAZE, ORB *(SURF requires OpenCV built with `OPENCV_ENABLE_NONFREE`; skipped in standard installs)*
  - **AI Models**: Xception CNN, EfficientNet CNN + LSTM, Grad-CAM, optional **Claim Photo Integrity v4** (phone / AI-generated image screening)
  - **Advanced Forensics**: ELA, Sobel & histogram
- Results:
  - Weighted **Overall Verdict** (`Authentic` / `Tampered` / `Review needed`)
  - Classical algorithm cards
  - AI model cards with confidence and Grad-CAM heatmaps
  - Claim Photo Integrity screening result
  - Comparative table of all signals
  - **ELA / Sobel / Histogram** tab
  - **Pair Comparison** tab
  - **AI Forensic Analyst** panel
- Downloadable **PDF** and **HTML** reports

### Pair comparison (reference A vs comparison B)
- Upload image B inside the Pair Comparison tab
- Metrics:
  - **SHA-256 Match** (byte-for-byte identity)
  - **Dimensions Match**
  - **ELA Flag A** and **ELA Flag B**
  - **`|A − B|` pixel-difference image**
- Download **JSON** and **TXT** pair reports
- A hash mismatch alone does not prove manipulation (re-saving, metadata edits, or format conversion also change the hash)

### AI Forensic Analyst
- Reads all signals (classical + AI + ELA + guard + verdict)
- Writes a cautious natural-language **Summary**, **Key Evidence**, and **Recommendation**
- Two modes, chosen automatically:
  - **Rule-based** (`deterministic-expert`) — always available, offline, fast
  - **LLM** (`qwen2.5:1.5b` via local Ollama) — richer phrasing, 100% local

### Batch Evaluation (Workspace: Batch Evaluation + CLI)
- Built-in folders under `data/eval/`:
  - `authentic/` → true label: **Authentic**
  - `tampered/` → true label: **Tampered**
  - `resaved/` → re-saved originals → true label: **Authentic** (tests false alarms)
  - `casia_v2/` → auto-detects `CASIA2/Au` (Authentic) and `CASIA2/Tp` (Tampered)
- Optional **Extra directory** input with selectable ground-truth label
- Optional **Fast mode** (skip Xception / EfficientNet) for quick CPU runs
- Outputs:
  - **Accuracy, Precision, Recall, F1**
  - **Confusion Matrix** (TP / TN / FP / FN)
  - **Per-source / per-class predictions table**
  - **Misclassified examples** (False Positives & False Negatives thumbnails)
  - **Download evaluation CSV**
- Also runnable from bash: `./app.sh eval --n 20 --skip-ai`

### Automation (`app.sh`)
- `setup` — installs `python312`, `git-lfs`, `ollama` if needed; pulls LFS weights; creates `.venv`; installs `requirements-min.txt` once
- `ai` / `ai-stop` — start/stop Ollama and ensure `qwen2.5:1.5b` is pulled
- `pull-guard` — preloads/caches the Claim Photo Integrity v4 guard model weights
- `start` / `run` / `stop` / `restart` — lazily ensure venv, launch Streamlit on port 8501 (opens Zen Browser if available)
- `eval` — runs `tools/evaluate.py` with passed arguments
- `test` — runs `pytest tests/` inside the project venv
- `clean` — removes `.venv`, `streamlit.log`, `ollama.log`

## Acknowledgements

This repository builds upon [IFDS](https://github.com/mo-tunn/IFDS), originally created by **Mete Kizilcik** and distributed under the MIT License. Thank you for open-sourcing the foundational project. The original copyright and license notice in `LICENSE` remain intact alongside local modifications and additions.
