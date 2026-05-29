import sqlite3
import math
import os
from rapidfuzz import process, fuzz
from typing import List, Dict, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'pharmatrack.db')

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi, delta_lambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2.0) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * \
        math.sin(delta_lambda / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

class PharmacyLocator:
    def __init__(self, db_path: str = DB_PATH):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._load_medicine_corpus()

    def _load_medicine_corpus(self):
        cur = self.conn.cursor()
        try:
            cur.execute("SELECT brand_name FROM medicines UNION SELECT salt_name FROM generic_salts")
            self.medicine_corpus = [row[0] for row in cur.fetchall()]
        except sqlite3.OperationalError:
            self.medicine_corpus = []

    def fuzzy_match_medicine(self, query: str) -> Optional[str]:
        if not self.medicine_corpus: return None
        result = process.extractOne(query, self.medicine_corpus, scorer=fuzz.WRatio)
        return result[0] if result and result[1] > 70 else None

    def search(self, lat: float, lng: float, radius_km: float, medicine_query: str) -> Dict:
        corrected_medicine = self.fuzzy_match_medicine(medicine_query)
        if not corrected_medicine:
            return {"error": "Medicine not found or recognized."}
        
        delta = radius_km / 111.0
        cur = self.conn.cursor()
        cur.execute('''
            SELECT p.pharmacy_id, p.name, p.latitude, p.longitude, p.address
            FROM pharmacy_rtree r
            JOIN pharmacies p ON r.id = p.rowid
            WHERE r.min_lat >= ? AND r.max_lat <= ?
              AND r.min_lng >= ? AND r.max_lng <= ?
        ''', (lat - delta, lat + delta, lng - delta, lng + delta))
        
        candidates = cur.fetchall()
        results = []
        for c in candidates:
            dist = haversine(lat, lng, c['latitude'], c['longitude'])
            if dist <= radius_km:
                cur.execute('''
                    SELECT closing_stock FROM inventory 
                    WHERE pharmacy_id = ? AND drug_name = ?
                    ORDER BY log_date DESC LIMIT 1
                ''', (c['pharmacy_id'], corrected_medicine))
                stock_row = cur.fetchone()
                stock_level = stock_row['closing_stock'] if stock_row else 0
                
                if stock_level > 0:
                    results.append({
                        "pharmacy_id": c['pharmacy_id'],
                        "name": c['name'], "distance_km": round(dist, 2),
                        "stock_level": stock_level
                    })

        results.sort(key=lambda x: (x['distance_km'], -x['stock_level']))
        return {"query_corrected": corrected_medicine, "results": results[:10]}

    def explain(self, search_results: Dict, lang='EN') -> str:
        count = len(search_results.get('results', []))
        dist = search_results.get('results', [{}])[0].get('distance_km', 'N/A') if count > 0 else 'N/A'
        med = search_results.get('query_corrected', 'the medicine')
        
        if lang == 'EN': return f"Found {count} pharmacies carrying {med} near you. The closest is {dist} km away."
        elif lang == 'KN': return f"{med} ಹೊಂದಿರುವ {count} ಔಷಧಾಲಯಗಳು ಪತ್ತೆಯಾಗಿವೆ. ಹತ್ತಿರದ ಔಷಧಾಲಯ {dist} ಕಿಮೀ ದೂರದಲ್ಲಿದೆ."
        return f"Found {count} results."

    def close(self):
        self.conn.close()
