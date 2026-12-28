#!/bin/bash

set -euo pipefail
cd "$(dirname "$0")"

ACTION="${1:-}"
echo "$ACTION"

install_pkg() {
    local pkg="$1"
    if command -v yay >/dev/null 2>&1; then
        yay -S --needed "$pkg"
    elif command -v paru >/dev/null 2>&1; then
        paru -S --needed "$pkg"
    elif command -v pacman >/dev/null 2>&1; then
        sudo pacman -S --needed "$pkg"
    else
        echo "Package '$pkg' is missing. Install it manually for your OS."
        exit 1
    fi
}

ensure_venv() {
    if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python --version 2>/dev/null | grep -q "3\.12"; then
        if ! command -v python3.12 >/dev/null 2>&1; then
            install_pkg python312
        fi
        echo "creating .venv with python3.12 ..."
        rm -rf .venv
        python3.12 -m venv .venv
    fi
    source .venv/bin/activate
    if [[ ! -f .venv/.deps-installed ]] || [[ requirements-min.txt -nt .venv/.deps-installed ]]; then
        echo "installing core python packages ..."
        pip install --upgrade pip
        pip install -r requirements-min.txt
        touch .venv/.deps-installed
    fi
}

open_browser() {
    if command -v zen-browser >/dev/null 2>&1; then
        zen-browser http://localhost:8501 &
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open http://localhost:8501 &
    elif command -v open >/dev/null 2>&1; then
        open http://localhost:8501 &
    fi
}

stop_streamlit() {
    pkill -f "streamlit run app.py" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        pgrep -f "streamlit run app.py" >/dev/null 2>&1 || break
        sleep 0.5
    done
}

if [[ "$ACTION" == "setup" ]]; then
    if ! command -v git-lfs >/dev/null 2>&1; then
        install_pkg git-lfs
    fi
    if ! command -v ollama >/dev/null 2>&1; then
        install_pkg ollama
    fi
    git lfs install
    git lfs pull
    ensure_venv
    echo "setup is done"

elif [[ "$ACTION" == "ai" ]]; then
    if ! command -v ollama >/dev/null 2>&1; then
        install_pkg ollama
    fi
    if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        nohup ollama serve > ollama.log 2>&1 &
        sleep 2
    fi
    if ! ollama list | grep -q "qwen2.5:1.5b"; then
        ollama pull qwen2.5:1.5b
    fi
    echo "the ai is on"

elif [[ "$ACTION" == "ai-stop" ]]; then
    pkill -f "ollama serve" 2>/dev/null || true
    echo "the ai is off"

elif [[ "$ACTION" == "run" ]]; then
    ensure_venv
    streamlit run app.py --server.port 8501

elif [[ "$ACTION" == "start" ]]; then
    ensure_venv
    nohup streamlit run app.py --server.port 8501 > streamlit.log 2>&1 &
    open_browser
    echo "the app is on"

elif [[ "$ACTION" == "stop" ]]; then
    stop_streamlit
    echo "the app is off"

elif [[ "$ACTION" == "restart" ]]; then
    stop_streamlit
    ensure_venv
    nohup streamlit run app.py --server.port 8501 > streamlit.log 2>&1 &
    open_browser
    echo "the app is restarted"

elif [[ "$ACTION" == "eval" ]]; then
    ensure_venv
    shift || true
    python tools/evaluate.py "$@"

elif [[ "$ACTION" == "pull-guard" ]]; then
    ensure_venv
    if [[ -f requirements-ai.txt ]] && ! .venv/bin/python -c "import torch, transformers, c2pa" >/dev/null 2>&1; then
        echo "installing optional AI guard packages ..."
        pip install -r requirements-ai.txt
    fi
    python - <<'PY'
from src.ai_models.claim_photo_integrity_model import ClaimPhotoIntegrityModel

model = ClaimPhotoIntegrityModel()
model.load_weights()
print("claim-photo model cached")
PY

elif [[ "$ACTION" == "clean" ]]; then
    rm -rf .venv streamlit.log ollama.log
    echo "cleaned"

elif [[ "$ACTION" == "test" ]]; then
    ensure_venv
    if [[ -f requirements-dev.txt ]] && ! .venv/bin/python -c "import pytest" >/dev/null 2>&1; then
        echo "installing dev packages ..."
        pip install -r requirements-dev.txt
    fi
    shift || true
    pytest tests/ "$@"

else
    echo "usage: $0 {setup|ai|ai-stop|run|start|stop|restart|eval|test|pull-guard|clean}"
fi
