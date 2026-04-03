#!/bin/bash
# ============================================
# FRIDAY TTS Server — Remote Machine Setup
# ============================================
# Run this on your remote GPU machine:
#   chmod +x setup_remote.sh && ./setup_remote.sh

set -e

echo "=== FRIDAY TTS Server Setup ==="

# 1. Clone the repo (if not already done)
if [ ! -d "JARVIS" ]; then
    echo "[1/5] Cloning JARVIS repo..."
    git clone https://github.com/HarmishZala/JARVIS.git
    cd JARVIS
else
    echo "[1/5] JARVIS directory found, using existing..."
    cd JARVIS
    git pull
fi

# 2. Create venv
echo "[2/5] Setting up Python environment..."
python3 -m venv tts_venv
source tts_venv/bin/activate

# 3. Install Higgs Audio
echo "[3/5] Installing Higgs Audio v2..."
cd higgs-audio
pip install -r requirements.txt
pip install -e .
cd ..

# 4. Install server dependencies
echo "[4/5] Installing TTS server dependencies..."
cd tts_server
pip install -r requirements.txt

# 5. Print info
echo ""
echo "=== Setup Complete ==="
echo ""
echo "Your IP addresses:"
echo "  Internal: $(hostname -I 2>/dev/null || echo 'run: hostname -I')"
echo "  Public:   $(curl -s ifconfig.me 2>/dev/null || echo 'run: curl ifconfig.me')"
echo ""
echo "To start the server:"
echo "  cd JARVIS && source tts_venv/bin/activate && python tts_server/server.py"
echo ""
echo "To auto-start on boot, run:"
echo "  bash tts_server/install_service.sh"
