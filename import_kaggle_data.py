import os
import pandas as pd
import numpy as np

KAGGLE_PATH = r"C:\Users\muzam\.cache\kagglehub\datasets\shudhanshusingh\az-medicine-dataset-of-india\versions\1"
OUTPUT_DIR = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold"

print("🔍 Locating Kaggle dataset...")
csv_file = [f for f in os.listdir(KAGGLE_PATH) if f.endswith('.csv')][0]
df = pd.read_csv(os.path.join(KAGGLE_PATH, csv_file))

print(f"✅ Loaded raw dataset: {df.shape[0]} rows.")

# ── 1. Clean & Format Medicines ──
print("🧹 Cleaning data...")
# Use 'name' as brand_name, 'short_composition1' as generic_salt, 'price(₹)' as market_price
df['brand_name'] = df['name'].str.strip()
df['generic_salt'] = df['short_composition1'].fillna('Unknown').str.strip()
df['market_price'] = pd.to_numeric(df['price(₹)'], errors='coerce').fillna(50.0).round(2)

# Generate a synthetic NLEM price (typically 20% to 60% cheaper)
df['nlem_price'] = (df['market_price'] * np.random.uniform(0.4, 0.8, size=len(df))).round(2)

# Ensure unique brand names to avoid duplication
df = df.drop_duplicates(subset=['brand_name'])

# Create medicine_id
df['medicine_id'] = [f"KMED_{i:06d}" for i in range(1, len(df) + 1)]

# Select final columns to match our expected format
final_df = df[['medicine_id', 'brand_name', 'generic_salt', 'nlem_price', 'market_price']]

print(f"📦 Final clean dataset: {final_df.shape[0]} unique branded medicines.")

# ── 2. Save to Gold Data ──
os.makedirs(OUTPUT_DIR, exist_ok=True)
out_path = os.path.join(OUTPUT_DIR, 'medicines.csv')
final_df.to_csv(out_path, index=False)
print(f"💾 Saved updated massive medicines catalog to {out_path}")
