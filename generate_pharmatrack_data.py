import os
import csv
import random
from datetime import datetime, timedelta

# Cities and approx lat/lng base coordinates
cities = {
    'Delhi': (28.6139, 77.2090),
    'Mumbai': (19.0760, 72.8777),
    'Bangalore': (12.9716, 77.5946),
    'Hyderabad': (17.3850, 78.4867),
    'Chennai': (13.0827, 80.2707)
}

output_dir = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold"
os.makedirs(output_dir, exist_ok=True)

# 1. 500 pharmacy records
print("Generating pharmacies...")
with open(os.path.join(output_dir, 'pharmacies.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['pharmacy_id', 'name', 'city', 'latitude', 'longitude', 'address'])
    for i in range(1, 501):
        city = list(cities.keys())[(i-1) % 5]  # evenly distribute
        lat_base, lng_base = cities[city]
        lat = round(lat_base + random.uniform(-0.1, 0.1), 6)
        lng = round(lng_base + random.uniform(-0.1, 0.1), 6)
        writer.writerow([
            f"PH_{i:04d}",
            f"{city} PharmaPlus {i}",
            city, lat, lng,
            f"Street {random.randint(1,50)}, {city} Core"
        ])

# 2. 300 medicines
print("Generating medicines...")
salts = ['Paracetamol', 'Amoxicillin', 'Azithromycin', 'Omeprazole', 'Pantoprazole', 
         'Metformin', 'Amlodipine', 'Ibuprofen', 'Ciprofloxacin', 'Atorvastatin',
         'Cetirizine', 'Losartan', 'Aspirin', 'Levothyroxine', 'Glimepiride']
brands = ['Nova', 'Medi', 'Bio', 'Cura', 'Heal', 'Apex', 'Zen']

with open(os.path.join(output_dir, 'medicines.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['medicine_id', 'brand_name', 'generic_salt', 'nlem_price', 'market_price'])
    for i in range(1, 301):
        salt = salts[i % len(salts)]
        brand = f"{random.choice(brands)}-{salt[:3].upper()} {random.randint(1,5)*100}mg"
        nlem_price = round(random.uniform(2.0, 50.0), 2)
        market_price = round(nlem_price * random.uniform(1.2, 5.0), 2)  # Brand premium padding
        writer.writerow([f"MED_{i:04d}", brand, salt, nlem_price, market_price])

# 3. 30 days inventory for 10 critical drugs
print("Generating inventory data...")
critical_drugs = ['Insulin', 'Paracetamol', 'Amoxicillin', 'Azithromycin', 'Omeprazole', 
                  'Metformin', 'Amlodipine', 'Ibuprofen', 'Pantoprazole', 'Atorvastatin']
start_date = datetime.now() - timedelta(days=30)

with open(os.path.join(output_dir, 'inventory.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['date', 'pharmacy_id', 'drug_name', 'opening_stock', 'sales', 'restock_amount', 'closing_stock'])
    # Mapping to 10 distinct pharmacies for inventory simulation
    pharmacies = [f"PH_{i:04d}" for i in range(1, 11)] 
    for pharm in pharmacies:
        for drug in critical_drugs:
            stock = random.randint(150, 400)
            for day in range(30):
                dts = (start_date + timedelta(days=day)).strftime('%Y-%m-%d')
                sales = random.randint(5, 30)
                restock = random.randint(100, 200) if stock < 50 else 0
                opening = stock
                stock = opening - sales + restock
                writer.writerow([dts, pharm, drug, opening, sales, restock, stock])

print("Data generation complete.")
