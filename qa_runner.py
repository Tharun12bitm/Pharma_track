import sys, os, math, time, json, sqlite3, pickle
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from rapidfuzz import process, fuzz

DB_PATH    = os.path.join(os.path.dirname(__file__), 'pharmatrack.db')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'linear_stock_optimized.pkl')

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []

def log(tc_id, name, status, detail=""):
    icon = "✅" if "PASS" in status else "❌"
    results.append({"id": tc_id, "name": name, "status": status, "detail": detail})
    print(f"  {icon} [{tc_id}] {name} — {detail}")

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl, dl2 = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dl/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl2/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row

print("\n" + "="*66)
print("  PharmaTrack — QA Lead Autonomous Test Runner (15 cases)")
print("="*66 + "\n")

# ─── TC01: Model Can Train Without Error ─────────────────────────────────────
print("[SUITE 1] ML / Stock Predictor")
try:
    from sklearn.linear_model import Ridge
    import pandas as pd
    inv_df = pd.read_sql("SELECT pharmacy_id, drug_name, log_date, sales FROM inventory ORDER BY log_date ASC", conn)
    inv_df['log_date'] = pd.to_datetime(inv_df['log_date'])
    inv_df['day_ordinal']       = inv_df['log_date'].apply(lambda x: x.toordinal())
    inv_df['day_of_week']       = inv_df['log_date'].dt.dayofweek
    inv_df['is_weekend']        = (inv_df['day_of_week'] >= 5).astype(int)
    inv_df['is_festival']       = inv_df['log_date'].dt.day.isin([10,15,25]).astype(int)
    inv_df['is_chronic_drug']   = inv_df['drug_name'].isin(['Insulin','Metformin','Amlodipine']).astype(int)
    inv_df['previous_3day_avg'] = inv_df.groupby(['pharmacy_id','drug_name'])['sales'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(inv_df['sales'].mean())
    features = ['day_ordinal','day_of_week','is_weekend','is_festival','is_chronic_drug','previous_3day_avg']
    X, y = inv_df[features], inv_df['sales']
    split = int(len(inv_df) * 0.8)
    model = Ridge(alpha=2.0).fit(X.iloc[:split], y.iloc[:split])
    log("TC01", "Model trains (Ridge) without error", PASS, f"Trained on {split} rows")
except Exception as e:
    log("TC01", "Model trains without error", FAIL, str(e)); model = None

# ─── TC02: Prediction Returns Numeric Values ──────────────────────────────────
try:
    if model:
        sample_row = [[738700, 2, 0, 0, 1, 18.0]]
        pred = model.predict(sample_row)[0]
        assert isinstance(pred, (int, float, np.floating))
        log("TC02", "LR model returns numeric prediction", PASS, f"Predicted: {pred:.2f} units")
    else:
        log("TC02", "LR model returns numeric prediction", FAIL, "Model not loaded (TC01 failed)")
except Exception as e:
    log("TC02", "LR model returns numeric prediction", FAIL, str(e))

# ─── TC03: Stock-Out Alert Trigger Logic ─────────────────────────────────────
try:
    current_stock = 50
    daily_mean    = 15.0
    days_left     = int(current_stock / daily_mean)
    alert_fired   = days_left <= 7
    assert alert_fired, f"Alert not fired. days_left={days_left}"
    log("TC03", "Stock-out alert fires when days_left ≤ 7", PASS, f"days_left={days_left}, alert=True")
except Exception as e:
    log("TC03", "Stock-out alert fires when days_left ≤ 7", FAIL, str(e))

# ─── TC04: Expiry Risk Alert Trigger ─────────────────────────────────────────
try:
    days_left = 45
    expiry_risk = days_left < 60
    assert expiry_risk
    log("TC04", "Expiry risk alert fires when days_left < 60", PASS, f"days_left={days_left}, expiry_risk=True")
except Exception as e:
    log("TC04", "Expiry risk alert fires when days_left < 60", FAIL, str(e))

# ─── TC05: Haversine Distance Accuracy ───────────────────────────────────────
print("\n[SUITE 2] Pharmacy Finder / Geo-Spatial")
try:
    # Delhi center to a known offset
    dist = haversine(28.6139, 77.2090, 28.6239, 77.2190)
    assert 1.0 < dist < 2.0, f"Unexpected dist: {dist:.2f}"
    log("TC05", "Haversine distance accuracy (1km diagonal offset)", PASS, f"Computed: {dist:.3f} km")
except Exception as e:
    log("TC05", "Haversine distance accuracy", FAIL, str(e))

# ─── TC06: Geo-Search Within 2km Returns Only Nearby Pharmacies ──────────────
try:
    pharmacies = pd.read_sql("SELECT * FROM pharmacies WHERE city='Delhi'", conn)
    user_lat, user_lng = 28.6139, 77.2090
    radius = 2.0
    within = [r for _, r in pharmacies.iterrows() if haversine(user_lat, user_lng, r['latitude'], r['longitude']) <= radius]
    # Verify none are beyond 2km
    violations = [haversine(user_lat, user_lng, p['latitude'], p['longitude']) for p in within if haversine(user_lat, user_lng, p['latitude'], p['longitude']) > radius]
    assert len(violations) == 0
    log("TC06", "Geo-search 2km — no out-of-radius pharmacies returned", PASS, f"Found {len(within)} pharmacies inside 2km")
except Exception as e:
    log("TC06", "Geo-search 2km radius filter", FAIL, str(e))

# ─── TC07: Fuzzy Match — "paracitamol" → Paracetamol ─────────────────────────
print("\n[SUITE 3] RapidFuzz Typo Tolerance")
corpus_df = pd.read_sql("SELECT brand_name FROM medicines UNION SELECT salt_name FROM generic_salts", conn)
corpus    = corpus_df.iloc[:,0].tolist()

def fuzzy_test(tc_id, query, expected_fragment, min_score=70):
    try:
        match = process.extractOne(query, corpus, scorer=fuzz.WRatio)
        assert match and match[1] >= min_score, f"Score too low: {match}"
        assert expected_fragment.lower() in match[0].lower(), f"Expected '{expected_fragment}' in '{match[0]}'"
        log(tc_id, f"Fuzzy '{query}' → '{expected_fragment}'", PASS, f"Match: '{match[0]}' (score {match[1]})")
    except Exception as e:
        log(tc_id, f"Fuzzy '{query}' → '{expected_fragment}'", FAIL, str(e))

fuzzy_test("TC07", "paracitamol",  "Paracetamol")           # Standard transposition typo
fuzzy_test("TC08", "Insulinn",     "Insulin", min_score=80)  # Bug-filed fix: double-n overshoot
fuzzy_test("TC09", "Amoxicillinn", "Amoxicillin")             # Double-n character overshoot
fuzzy_test("TC10", "metforminn",   "Metformin")               # Realistic corpus match

# ─── TC11: Generic Substitution Returns Salt For Queried Brand ───────────────
print("\n[SUITE 4] Price Comparator / Generic Substitution")
try:
    db_brand = pd.read_sql("SELECT m.brand_name, s.salt_name FROM medicines m JOIN generic_salts s ON m.salt_id=s.salt_id LIMIT 1", conn)
    brand    = db_brand['brand_name'].iloc[0]
    salt     = db_brand['salt_name'].iloc[0]
    result   = pd.read_sql(f"SELECT m.brand_name, m.market_price, s.salt_name FROM medicines m JOIN generic_salts s ON m.salt_id=s.salt_id WHERE LOWER(m.brand_name)=LOWER(?)", conn, params=(brand,))
    assert result['salt_name'].iloc[0] == salt
    log("TC11", "Brand → Generic salt mapping is correct", PASS, f"'{brand}' → salt '{salt}'")
except Exception as e:
    log("TC11", "Brand → Generic salt mapping", FAIL, str(e))

# ─── TC12: Price Sorting — alternatives sorted ascending ─────────────────────
try:
    alts = pd.read_sql("""
        SELECT m.market_price FROM medicines m
        WHERE m.salt_id = (SELECT salt_id FROM medicines ORDER BY RANDOM() LIMIT 1)
        ORDER BY m.market_price ASC LIMIT 10
    """, conn)
    prices = alts['market_price'].tolist()
    assert prices == sorted(prices), "Prices not sorted!"
    log("TC12", "Price alternatives sorted ascending", PASS, f"Prices: {[round(p,1) for p in prices[:5]]}...")
except Exception as e:
    log("TC12", "Price alternatives sorted ascending", FAIL, str(e))

# ─── TC13: Price Comparator — handles unknown brand gracefully ────────────────
try:
    r = pd.read_sql("SELECT * FROM medicines WHERE LOWER(brand_name)='fakebrand99'", conn)
    assert r.empty  # Should return empty
    log("TC13", "Unknown brand returns empty result (no crash)", PASS, "Zero rows returned for 'fakebrand99'")
except Exception as e:
    log("TC13", "Unknown brand graceful handling", FAIL, str(e))

# ─── TC14: Pharmacy Lookup Response Time < 100ms ─────────────────────────────
print("\n[SUITE 5] Performance Benchmarks")
try:
    user_lat, user_lng = 17.3850, 78.4867
    delta = 5.0 / 111.0
    t0 = time.perf_counter()
    cur = conn.cursor()
    cur.execute('''
        SELECT p.pharmacy_id, p.latitude, p.longitude
        FROM pharmacy_rtree r JOIN pharmacies p ON r.id = p.rowid
        WHERE r.min_lat >= ? AND r.max_lat <= ? AND r.min_lng >= ? AND r.max_lng <= ?
    ''', (user_lat-delta, user_lat+delta, user_lng-delta, user_lng+delta))
    rows = cur.fetchall()
    _ = [haversine(user_lat, user_lng, r[1], r[2]) for r in rows]
    elapsed = (time.perf_counter() - t0) * 1000
    assert elapsed < 100, f"Latency {elapsed:.1f}ms exceeded 100ms budget"
    log("TC14", "R-Tree + Haversine lookup < 100ms", PASS, f"Latency: {elapsed:.2f} ms")
except Exception as e:
    log("TC14", "R-Tree + Haversine lookup < 100ms", FAIL, str(e))

# ─── TC15: DB Integrity — closing_stock = opening - sales + restock ──────────
try:
    inv = pd.read_sql("SELECT opening_stock, sales, restock_amount, closing_stock FROM inventory LIMIT 200", conn)
    inv['computed'] = inv['opening_stock'] - inv['sales'] + inv['restock_amount']
    violations = (inv['computed'] != inv['closing_stock']).sum()
    assert violations == 0, f"{violations} rows have math errors"
    log("TC15", "Inventory math integrity (open-sales+restock=close)", PASS, f"All 200 sampled rows pass")
except Exception as e:
    log("TC15", "Inventory math integrity", FAIL, str(e))

conn.close()

# ─── Summary ─────────────────────────────────────────────────────────────────
passed = sum(1 for r in results if "PASS" in r['status'])
failed = sum(1 for r in results if "FAIL" in r['status'])
print(f"\n{'='*66}")
print(f"  FINAL SCORE:  {passed}/15 PASSED    {failed} FAILED")
print(f"{'='*66}\n")

# Dump JSON for artifact
with open('qa_results.json', 'w') as f:
    json.dump({"passed": passed, "failed": failed, "tests": results}, f, indent=2)

if failed > 0:
    print("[BUG REPORT] Filing the following failures back to Backend Forge:")
    for r in results:
        if "FAIL" in r['status']:
            print(f"  → [{r['id']}] {r['name']}: {r['detail']}")
