#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  PharmaTrack — One-Click Launch Script
#  Run: bash run.sh
# ─────────────────────────────────────────────────────────────────────────────

set -e

YELLOW='\033[1;33m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m'

echo ""
echo -e "${YELLOW}💊 PharmaTrack — Nano Banana Pro 2 Edition${NC}"
echo -e "${CYAN}   AI-Powered Pharmaceutical Intelligence for Indian Hospitals${NC}"
echo ""

# Step 1: Install dependencies
echo -e "${GREEN}[1/4] Installing dependencies...${NC}"
pip install -r requirements.txt --quiet

# Step 2: Ingest Massive Datasets (Kaggle A-Z Medicine)
echo -e "${GREEN}[2/5] Ingesting 250k+ row A-Z Indian Medicine dataset...${NC}"
python import_kaggle_data.py
python src/import_brand_data.py

# Step 3: Geographic Boundary Processing
echo -e "${GREEN}[3/5] Processing high-accuracy GIS shapefiles...${NC}"
python src/process_shapefiles.py

# Step 4: Set up database
echo -e "${GREEN}[4/5] Initialising SQLite database with R-Tree spatial index...${NC}"
python src/db_setup.py

# Step 5: Train ML Models (Stock + DDI)
echo -e "${GREEN}[5/5] Training Stock Forecaster & DDI Knowledge Engine...${NC}"
python src/train_brain.py
python src/train_ddi_model.py

# Launch
echo ""
echo -e "${YELLOW}🚀 Launching PharmaTrack Dashboard...${NC}"
echo -e "${CYAN}   Open: http://localhost:8501${NC}"
echo ""

python -m streamlit run app.py --server.port 8501
