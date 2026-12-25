#!/usr/bin/env bash
# install.sh — one-shot setup for job-search on a fresh VPS.
# Run once: bash install.sh
set -euo pipefail

INSTALL_DIR="/opt/job-search"
SERVICE_NAME="job-search"
VENV_DIR="$INSTALL_DIR/.venv"
PYTHON_MIN="3.10"

# --- Pre-flight checks ---
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found"; exit 1; }
PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python $PY_VER detected"

if command -v uv >/dev/null 2>&1; then
    echo "uv already installed"
else
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# --- Sync dependencies ---
echo "Installing Python dependencies..."
cd "$INSTALL_DIR"
uv sync

# --- Systemd service ---
echo "Installing systemd service..."
cp -n .env.example .env 2>/dev/null || true
cat > "/etc/systemd/system/$SERVICE_NAME.service" <<EOF
[Unit]
Description=job-search daemon (scheduler + web UI)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=$INSTALL_DIR
ExecStart=$VENV_DIR/bin/job-search daemon
Restart=on-failure
RestartSec=10
Environment=PYTHONUNBUFFERED=1
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "$SERVICE_NAME"
echo "Service installed. Edit $INSTALL_DIR/.env with your secrets, then:"
echo "  systemctl start $SERVICE_NAME"

# --- Bash completions ---
COMPLETIONS_DIR="/etc/bash_completion.d"
mkdir -p "$COMPLETIONS_DIR"
cat > "$COMPLETIONS_DIR/job-search" <<'COMPLETIONS'
_job_search_completions() {
    local cur="${COMP_WORDS[COMP_CWORD]}"
    local commands="daemon run replay status migrate logs vacuum serve"
    if [ "$COMP_CWORD" -eq 1 ]; then
        COMPREPLY=($(compgen -W "$commands" -- "$cur"))
    elif [ "$COMP_CWORD" -eq 2 ]; then
        case "${COMP_WORDS[1]}" in
            run)
                COMPREPLY=($(compgen -W "--hours-old --limit --no-ai --dry-run --backfill --max-llm-calls --config --db-path" -- "$cur"))
                ;;
            daemon)
                COMPREPLY=($(compgen -W "--host --port --config --interval-seconds" -- "$cur"))
                ;;
            migrate)
                COMPREPLY=($(compgen -W "schema" -- "$cur"))
                ;;
        esac
    fi
}
complete -F _job_search_completions job-search
COMPLETIONS

echo "Bash completions installed at $COMPLETIONS_DIR/job-search"
echo "Source it:  source $COMPLETIONS_DIR/job-search"
echo ""
echo "=== Setup complete ==="
echo "1. Edit $INSTALL_DIR/.env with your secrets"
echo "2. Edit $INSTALL_DIR/config.yaml if needed"
echo "3. systemctl start $SERVICE_NAME"
echo "4. Health check: curl http://127.0.0.1:8185/health"
