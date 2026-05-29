import sqlite3
import os
from typing import Dict, List

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'pharmatrack.db')

class PriceComparator:
    def __init__(self, db_path: str = DB_PATH):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

    def get_equivalents(self, brand_name: str) -> Dict:
        cur = self.conn.cursor()
        cur.execute('''
            SELECT m.medicine_id, m.brand_name, m.market_price, m.nlem_price, s.salt_id, s.salt_name
            FROM medicines m
            JOIN generic_salts s ON m.salt_id = s.salt_id
            WHERE LOWER(m.brand_name) = LOWER(?)
        ''', (brand_name.strip(),))
        
        queried = cur.fetchone()
        if not queried: return {"error": "Brand not found."}
        
        salt_id, input_price = queried['salt_id'], queried['market_price']
        
        cur.execute('''
            SELECT medicine_id, brand_name, market_price 
            FROM medicines 
            WHERE salt_id = ? AND LOWER(brand_name) != LOWER(?)
            ORDER BY market_price ASC
        ''', (salt_id, queried['brand_name']))
        
        alternatives = []
        for row in cur.fetchall():
            savings = input_price - row['market_price']
            if savings > 0:
                alternatives.append({
                    "medicine_id": row['medicine_id'], "brand_name": row['brand_name'],
                    "market_price": row['market_price'],
                    "savings_percentage": round((savings / input_price) * 100, 1)
                })

        return {
            "queried_brand": queried['brand_name'], "generic_salt": queried['salt_name'],
            "input_market_price": input_price, "alternatives": alternatives
        }

    def close(self):
        self.conn.close()
