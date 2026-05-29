import os
import geopandas as gpd
import json

KAGGLE_MAP_DIR = r"C:\Users\muzam\.cache\kagglehub\datasets\iamtapendu\india-map-state-district-boundaries\versions\1\India-map"
OUTPUT_GEOJSON = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold/india_districts.geojson"

# 1. Load the District Shapefile (IND_adm2)
print("🗺️ Loading India District Shapefile...")
shp_path = os.path.join(KAGGLE_MAP_DIR, "IND_adm2.shp")
gdf = gpd.read_file(shp_path)

# 2. Simplify geometry to reduce file size (preserve topology)
print("🧹 Simplifying Shapefile (tolerance=0.03)...")
gdf['geometry'] = gdf['geometry'].simplify(tolerance=0.03, preserve_topology=True)

# 3. Extract District metadata (Name + Lat/Lng centroid)
print("📍 Extracting District centroids for high-accuracy dropdown...")
districts_data = []
for _, row in gdf.iterrows():
    # Attempt to get name from common IND_adm2 attributes
    name = row.get('NAME_2', row.get('NAME_1', 'Unknown District'))
    state = row.get('NAME_1', 'Unknown State')
    centroid = row.geometry.centroid
    districts_data.append({
        'name': f"{name}, {state}",
        'lat': centroid.y,
        'lng': centroid.x
    })

# 4. Export to GeoJSON and JSON
print(f"📦 Exporting GeoJSON to {OUTPUT_GEOJSON}...")
os.makedirs(os.path.dirname(OUTPUT_GEOJSON), exist_ok=True)
gdf.to_file(OUTPUT_GEOJSON, driver='GeoJSON')

OUTPUT_JSON = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold/india_districts.json"
with open(OUTPUT_JSON, 'w') as f:
    json.dump(districts_data, f)

print(f"✅ State Boundaries and {len(districts_data)} District centroids successfully extracted!")

