import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'pharmatrack.db')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'gold')

def setup_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute('''
        CREATE TABLE IF NOT EXISTS pharmacies (
            pharmacy_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            address TEXT
        )
    ''')

    cur.execute('''
        CREATE VIRTUAL TABLE IF NOT EXISTS pharmacy_rtree USING rtree(
            id INTEGER PRIMARY KEY,
            min_lat REAL, max_lat REAL,
            min_lng REAL, max_lng REAL
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS generic_salts (
            salt_id INTEGER PRIMARY KEY AUTOINCREMENT,
            salt_name TEXT NOT NULL UNIQUE
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS medicines (
            medicine_id TEXT PRIMARY KEY,
            brand_name TEXT NOT NULL,
            salt_id INTEGER NOT NULL,
            nlem_price REAL,
            market_price REAL NOT NULL,
            FOREIGN KEY (salt_id) REFERENCES generic_salts(salt_id)
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS inventory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pharmacy_id TEXT NOT NULL,
            drug_name TEXT NOT NULL,
            log_date TEXT NOT NULL,
            opening_stock INTEGER NOT NULL,
            sales INTEGER NOT NULL,
            restock_amount INTEGER NOT NULL,
            closing_stock INTEGER NOT NULL,
            FOREIGN KEY (pharmacy_id) REFERENCES pharmacies(pharmacy_id)
        )
    ''')
    conn.commit()

    print("Loading data...")
    try:
        pharmacies = pd.read_csv(os.path.join(DATA_DIR, 'pharmacies.csv'))
        for _, row in pharmacies.iterrows():
            cur.execute(
                "INSERT OR IGNORE INTO pharmacies (pharmacy_id, name, city, latitude, longitude, address) VALUES (?, ?, ?, ?, ?, ?)",
                (row['pharmacy_id'], row['name'], row['city'], row['latitude'], row['longitude'], row['address'])
            )
            cur.execute("SELECT rowid FROM pharmacies WHERE pharmacy_id = ?", (row['pharmacy_id'],))
            row_result = cur.fetchone()
            if row_result:
                rowid = row_result[0]
                cur.execute(
                    "INSERT OR IGNORE INTO pharmacy_rtree (id, min_lat, max_lat, min_lng, max_lng) VALUES (?, ?, ?, ?, ?)",
                    (rowid, row['latitude'], row['latitude'], row['longitude'], row['longitude'])
                )
    except Exception as e:
        print("Error pharmacies:", e)

    try:
        medicines = pd.read_csv(os.path.join(DATA_DIR, 'medicines.csv'))
        unique_salts = medicines['generic_salt'].unique()
        for salt in unique_salts:
            cur.execute("INSERT OR IGNORE INTO generic_salts (salt_name) VALUES (?)", (salt,))
        
        for _, row in medicines.iterrows():
            cur.execute("SELECT salt_id FROM generic_salts WHERE salt_name = ?", (row['generic_salt'],))
            salt_id = cur.fetchone()[0]
            cur.execute(
                "INSERT OR IGNORE INTO medicines (medicine_id, brand_name, salt_id, nlem_price, market_price) VALUES (?, ?, ?, ?, ?)",
                (row['medicine_id'], row['brand_name'], salt_id, float(row['nlem_price']), float(row['market_price']))
            )
    except Exception as e:
        print("Error medicines:", e)

    try:
        inventory = pd.read_csv(os.path.join(DATA_DIR, 'inventory.csv'))
        for _, row in inventory.iterrows():
            cur.execute(
                "INSERT OR IGNORE INTO inventory (pharmacy_id, drug_name, log_date, opening_stock, sales, restock_amount, closing_stock) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (row['pharmacy_id'], row['drug_name'], str(row['date']), int(row['opening_stock']), int(row['sales']), int(row['restock_amount']), int(row['closing_stock']))
            )
    except Exception as e:
        print("Error inventory:", e)

    conn.commit()
    conn.close()
    print("Database setup complete.")

if __name__ == '__main__':
    setup_db()
