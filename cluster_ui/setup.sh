#!/bin/bash
# Run this once on the VM to set everything up
# Usage: cd /home/student/cluster_UI && bash setup.sh

set -e
echo "=== Cluster UI Setup ==="

PROJECT_DIR="/home/student/cluster_UI"

# ── 1. Python backend ─────────────────────────────────────────────────────────
echo ""
echo ">>> Installing Python dependencies..."
sudo apt update
sudo apt install -y python3-pip python3-venv nginx nodejs npm

cd "$PROJECT_DIR/backend"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
deactivate

# ── 2. Frontend build ─────────────────────────────────────────────────────────
echo ""
echo ">>> Installing frontend dependencies and building UI..."
cd "$PROJECT_DIR"
npm install
npm run build

# ── 3. Nginx ──────────────────────────────────────────────────────────────────
echo ""
echo ">>> Setting up Nginx..."
sudo cp "$PROJECT_DIR/nginx/cluster.conf" /etc/nginx/sites-available/cluster
sudo ln -sf /etc/nginx/sites-available/cluster /etc/nginx/sites-enabled/cluster
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl enable nginx
sudo systemctl restart nginx

# ── 4. systemd service for FastAPI ────────────────────────────────────────────
echo ""
echo ">>> Creating FastAPI systemd service..."
sudo tee /etc/systemd/system/cluster-api.service > /dev/null <<EOF
[Unit]
Description=Cluster UI FastAPI Backend
After=network.target docker.service
Requires=docker.service

[Service]
User=student
Group=student
SupplementaryGroups=docker
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WorkingDirectory=$PROJECT_DIR/backend
ExecStart=$PROJECT_DIR/backend/venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable cluster-api
sudo systemctl restart cluster-api

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "=== Setup complete ==="
echo ""
echo "  App:        http://118.139.133.91"
echo "  API docs:   http://118.139.133.91/api/docs"
echo "  API health: http://118.139.133.91/api/health"
echo ""
echo "  Check backend:  sudo systemctl status cluster-api"
echo "  Check nginx:    sudo systemctl status nginx"
echo "  Backend logs:   sudo journalctl -u cluster-api -f"
echo "  Rebuild UI:     cd /home/student/cluster_UI && npm run build"
