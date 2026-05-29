import os
import pandas as pd
import json

KAGGLE_BRANDS_DIR = r"C:\Users\muzam\.cache\kagglehub\datasets\rishgeeky\indian-pharmaceutical-products\versions\1"
OUTPUT_JSON = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold/salt_to_brand.json"

print("🔍 Locating Kaggle Pharmaceuticals Dataset...")
csv_file = [f for f in os.listdir(KAGGLE_BRANDS_DIR) if f.endswith('.csv')][0]
df = pd.read_csv(os.path.join(KAGGLE_BRANDS_DIR, csv_file))

print(f"✅ Loaded raw dataset: {df.shape[0]} rows.")

print("🧹 Grouping top brands by primary generic ingredient...")
# Clean primary ingredients
df['primary_ingredient'] = df['primary_ingredient'].astype(str).str.strip().str.lower()
df['brand_name'] = df['brand_name'].astype(str).str.strip()

# Build a fast mapping for the DDI Checker
# We want: { "paracetamol": ["Brand A", "Brand B", ...] }
salt_to_brand = {}

# Group by the primary ingredient, grabbing the top 10 most common brands/cheapest
for salt, group in df.groupby('primary_ingredient'):
    # Sort by price_inr if available
    try:
        group = group.sort_values('price_inr')
    except:
        pass
    
    # Deduplicate brands but keep the detailed row
    # Limit to 10 for UI brevity
    brands = []
    seen = set()
    for _, row in group.iterrows():
        bname = str(row.get('brand_name', '')).strip()
        if bname and bname not in seen and bname != "nan":
            seen.add(bname)
            # Compile detailed description
            manuf = str(row.get('manufacturer', 'Unknown Manufacturer'))
            tclass = str(row.get('therapeutic_class', 'General'))
            dosage = str(row.get('dosage_form', 'Tablet/Capsule'))
            
            detailed_desc = f"{bname} <br>&nbsp;&nbsp;<small style='color:#8b949e'>({tclass} · {dosage} · {manuf})</small>"
            brands.append(detailed_desc)
        if len(brands) >= 10:
            break
            
    if brands:
        salt_to_brand[salt] = brands

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, 'w') as f:
    json.dump(salt_to_brand, f)
    
print(f"📦 Extracted brand mappings for {len(salt_to_brand)} generic salts.")
