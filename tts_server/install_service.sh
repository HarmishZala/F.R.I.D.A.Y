#!/bin/bash
# ============================================
# Install FRIDAY TTS as a systemd service
# Auto-starts on boot + restarts on crash
# ============================================

set -e

JARVIS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="$JARVIS_DIR/tts_venv"
USER="$(whoami)"

echo "Setting up systemd service..."
echo "  JARVIS dir: $JARVIS_DIR"
echo "  Venv: $VENV_DIR"
echo "  User: $USER"

# Create systemd service file
sudo tee /etc/systemd/system/friday-tts.service > /dev/null <<EOF
[Unit]
Description=FRIDAY TTS Server (Higgs Audio v2)
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$JARVIS_DIR
ExecStart=$VENV_DIR/bin/python $JARVIS_DIR/tts_server/server.py
Restart=always
RestartSec=10
Environment=HIGGS_DEVICE=cuda
Environment=TTS_PORT=8100

[Install]
WantedBy=multi-user.target
EOF

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable friday-tts
sudo systemctl start friday-tts

echo ""
echo "=== Service installed ==="
echo "  Status:  sudo systemctl status friday-tts"
echo "  Logs:    sudo journalctl -u friday-tts -f"
echo "  Restart: sudo systemctl restart friday-tts"
echo ""
echo "The server will auto-start on every boot."
