import streamlit as st
import sqlite3
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import pickle, os, sys, math
from datetime import datetime, timedelta
from PIL import Image
import io
from geopy.distance import geodesic
from streamlit_js_eval import get_geolocation

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from rapidfuzz import process, fuzz

# ─── Config ──────────────────────────────────────────────────────────────────
DB_PATH    = os.path.join(os.path.dirname(__file__), 'pharmatrack.db')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'linear_stock_optimized.pkl')

st.set_page_config(page_title="PharmaTrack", page_icon="💊", layout="wide")

# ─── CSS (Nano Banana Pro 2) ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;background:#0d1117;color:#e6edf3;}
.stTabs [data-baseweb="tab-list"]{background:#161b22;border-radius:12px;padding:4px;}
.stTabs [data-baseweb="tab"]{color:#8b949e;border-radius:8px;padding:8px 20px;}
.stTabs [aria-selected="true"]{background:#f9f44d!important;color:#0d1117!important;font-weight:700;}
.metric-card{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:16px;text-align:center;}
.metric-value{font-size:2rem;font-weight:700;color:#f9f44d;}
.metric-label{font-size:.8rem;color:#8b949e;text-transform:uppercase;letter-spacing:1px;}
.alert-red{background:linear-gradient(135deg,#3d0000,#1a0000);border:1px solid #f94d4d;border-radius:12px;padding:16px;margin:8px 0;}
.alert-orange{background:linear-gradient(135deg,#3d1a00,#1a0a00);border:1px solid #f97b4d;border-radius:12px;padding:16px;margin:8px 0;}
.alert-green{background:linear-gradient(135deg,#003d00,#001a00);border:1px solid #4df97b;border-radius:12px;padding:16px;margin:8px 0;}
.results-card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px 18px;margin:6px 0;}
.badge-green{background:#1a3d1a;color:#4df97b;border:1px solid #4df97b;padding:2px 10px;border-radius:20px;font-size:.78rem;font-weight:600;}
.badge-red{background:#3d1a1a;color:#f94d4d;border:1px solid #f94d4d;padding:2px 10px;border-radius:20px;font-size:.78rem;font-weight:600;}
.badge-yellow{background:#3d3d00;color:#f9f44d;border:1px solid #f9f44d;padding:2px 10px;border-radius:20px;font-size:.78rem;font-weight:600;}
.savings-badge{background:#1a2d3d;color:#4dbef9;border:1px solid #4dbef9;padding:2px 10px;border-radius:20px;font-size:.78rem;font-weight:600;}
.ai-panel{background:linear-gradient(135deg,#161b22,#0d1117);border:1px solid #b14df9;border-radius:16px;padding:24px;}
section[data-testid="stSidebar"]{background:#0d1117!important;border-right:1px solid #30363d;}
</style>""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:10px 0 20px'>
  <span style='font-size:2.4rem;font-weight:900;color:#f9f44d;'>💊 PharmaTrack</span>
  <span style='font-size:.9rem;color:#8b949e;margin-left:12px;'>
    Nano Banana Pro 2 · Indian Hospital Intelligence System · ✨ Gemini AI</span>
</div>""", unsafe_allow_html=True)

# ─── DB Helpers ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

@st.cache_data
def load_pharmacies():
    return pd.read_sql("SELECT * FROM pharmacies", get_conn())

@st.cache_data
def load_medicines():
    return pd.read_sql("""
        SELECT m.medicine_id, m.brand_name, s.salt_name AS generic_salt,
               m.nlem_price, m.market_price
        FROM medicines m JOIN generic_salts s ON m.salt_id=s.salt_id
    """, get_conn())

@st.cache_data
def load_inventory(pharmacy_id, drug_name):
    return pd.read_sql(
        "SELECT log_date,sales,opening_stock,closing_stock FROM inventory "
        "WHERE pharmacy_id=? AND drug_name=? ORDER BY log_date ASC",
        get_conn(), params=(pharmacy_id, drug_name))

def high_precision_distance(lat1, lon1, lat2, lon2):
    """
    Algorithm: Geodesic (Karney/Vincenty) via Geopy
    Accuracy: High (Oblate Spheroid WGS-84)
    Target: Enterprise hospital precision
    """
    return geodesic((lat1, lon1), (lat2, lon2)).km

@st.cache_data
def load_district_coords():
    path = os.path.join(os.path.dirname(__file__), 'data', 'gold', 'india_districts.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            data = json.load(f)
            # Use dictionary for O(1) lookup
            return {d['name']: (d['lat'], d['lng']) for d in data}
    return {
        'Delhi':     (28.6139, 77.2090),
        'Mumbai':    (19.0760, 72.8777),
        'Bangalore': (12.9716, 77.5946),
        'Hyderabad': (17.3850, 78.4867),
        'Chennai':   (13.0827, 80.2707),
    }

CITY_COORDS = load_district_coords()


DRUG_CORPUS = ['Insulin','Paracetamol','Amoxicillin','Azithromycin','Omeprazole',
               'Metformin','Amlodipine','Ibuprofen','Pantoprazole','Atorvastatin',
               'Cetirizine','Losartan','Aspirin','Levothyroxine','Glimepiride',
               'Ciprofloxacin','Ceftriaxone','Doxycycline','Metronidazole','Ranitidine']

# ─── Gemini AI helper ────────────────────────────────────────────────────────
def call_gemini_vision(image_bytes: bytes, api_key: str) -> dict:
    """Send image to Gemini Flash Vision and extract medicines + location."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        img = Image.open(io.BytesIO(image_bytes))
        prompt = """You are a pharmaceutical AI assistant for Indian hospitals.

Analyze this image carefully. It may be a:
- Doctor's prescription (handwritten or printed)
- Medicine box / blister pack label
- Hospital discharge summary
- Medicine bottle label

Extract the following in JSON format only (no other text):
{
  "medicines": ["list of medicine/drug names found"],
  "city_hint": "Indian city name if visible in address/header, else null",
  "confidence": "high/medium/low",
  "notes": "brief description of what was found in the image"
}

For medicines, extract the generic salt names if possible (e.g. Paracetamol, not Crocin).
Return ONLY valid JSON."""

        response = model.generate_content([prompt, img])
        import re
        text = response.text.strip()
        # Enhanced Extraction: Find text between the first '{' and last '}'
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            text = match.group(1)
        else:
            # Fallback to current simple cleaning
            if '```' in text:
                text = text.split('```')[1]
                if text.startswith('json'):
                    text = text[4:]
        
        import json
        return json.loads(text.strip())
    except Exception as e:
        return {"medicines": [], "city_hint": None, "confidence": "low",
                "notes": f"Error: {str(e)}"}

def build_pharmacy_map(medicines_found: list, city: str, radius_km: float,
                       user_lat: float, user_lng: float) -> tuple:
    """Build a folium map showing pharmacies that carry detected medicines."""
    all_pharms = load_pharmacies()
    city_pharms = all_pharms[all_pharms['city'] == city]
    conn = get_conn()

    fmap = folium.Map(location=[user_lat, user_lng], zoom_start=13,
                      tiles='CartoDB dark_matter')

    # User location marker
    folium.Marker(
        [user_lat, user_lng],
        tooltip="📍 Your Location",
        icon=folium.Icon(color='purple', icon='home', prefix='fa')
    ).add_to(fmap)

    # Radius circle
    folium.Circle(
        [user_lat, user_lng], radius=radius_km * 1000,
        color='#b14df9', fill=True, fill_opacity=0.05, weight=2
    ).add_to(fmap)

    results = []
    drug_known = [m for m in medicines_found if m in DRUG_CORPUS]
    primary_drug = drug_known[0] if drug_known else (medicines_found[0] if medicines_found else None)

    for _, row in city_pharms.iterrows():
        dist = high_precision_distance(user_lat, user_lng, row['latitude'], row['longitude'])
        if dist > radius_km:
            continue

        stock_info = {}
        total_stock = 0
        for drug in (drug_known or ['Paracetamol']):
            cur = conn.cursor()
            cur.execute("SELECT closing_stock FROM inventory WHERE pharmacy_id=? "
                        "AND drug_name=? ORDER BY log_date DESC LIMIT 1",
                        (row['pharmacy_id'], drug))
            s = cur.fetchone()
            stock_info[drug] = s[0] if s else 0
            total_stock += stock_info.get(drug, 0)

        has_all = all(stock_info.get(d, 0) > 0 for d in (drug_known or []))
        color    = '#4df97b' if has_all else '#f97b4d' if total_stock > 0 else '#f94d4d'
        dot_col  = 'green'   if has_all else 'orange'  if total_stock > 0 else 'red'

        lines = "".join(
            f"<br>💊 {d}: <b style='color:{'#4df97b' if stock_info.get(d,0)>0 else '#f94d4d'}'>"
            f"{stock_info.get(d,0)} units</b>"
            for d in (drug_known or ['N/A'])
        )
        popup_html = f"""<div style='font-family:Inter,sans-serif;min-width:200px;'>
<b style='color:#f9f44d;font-size:1rem;'>{row['name']}</b><br>
<span style='color:#8b949e;font-size:.8rem;'>📍 {round(dist,2)} km away</span>
{lines}
</div>"""

        folium.CircleMarker(
            [row['latitude'], row['longitude']],
            radius=9, color=color, fill=True, fill_color=color, fill_opacity=0.85,
            tooltip=folium.Tooltip(popup_html, sticky=True)
        ).add_to(fmap)

        results.append({
            'name': row['name'], 'address': row['address'],
            'distance_km': round(dist, 2), 'stock_info': stock_info,
            'has_all': has_all, 'total_stock': total_stock,
            'lat': row['latitude'], 'lng': row['longitude']
        })

    results.sort(key=lambda x: (-x['has_all'], x['distance_km']))
    return fmap, results

# ─── TABS ────────────────────────────────────────────────────────────────────
tab_ai, tab1, tab2, tab3, tab_ddi = st.tabs([
    "✨ AI Scanner", "📈 Stock Optimizer", "🗺️ Pharmacy Finder", "💰 Price Comparator", "🔬 DDI Checker"
])

# ══════════════════════════ TAB 0: AI SCANNER ═════════════════════════════════
SCENARIO_PATH = os.path.join(os.path.dirname(__file__), 'data', 'gold', 'prescription_scenarios.csv')

with tab_ai:
    st.markdown("### ✨ AI Prescription Scanner")
    st.markdown(
        "<p style='color:#8b949e'>📷 <b>Camera</b> or 📁 <b>Upload</b> a prescription "
        "— Gemini Vision reads drugs → map shows exact pharmacies with live stock.</p>",
        unsafe_allow_html=True)

    col_ai1, col_ai2 = st.columns([1, 2])

    with col_ai1:
        st.markdown("<div class='ai-panel'>", unsafe_allow_html=True)

        # ── API Key ──
        st.markdown("**🔑 Gemini API Key**")
        api_key = st.text_input("", value="AIzaSyC6wmVVsG8RFovOyKt64LPrJ2qDdTKDTo4", 
                                type="password", placeholder="AIza...",
                                key="gemini_key", label_visibility="collapsed")
        st.caption("Free key → [aistudio.google.com](https://aistudio.google.com)")

        # ── Input mode selector ──
        st.markdown("**📷 Image Source**")
        input_mode = st.radio("", ["📁 Upload File", "📷 Use Camera"],
                              horizontal=True, label_visibility="collapsed")

        img_bytes = None
        if input_mode == "📁 Upload File":
            uploaded = st.file_uploader("", type=['jpg','jpeg','png','webp'],
                                        label_visibility="collapsed", key="img_upload")
            if uploaded:
                img_bytes = uploaded.read()
        else:
            cam_img = st.camera_input("Point camera at your prescription",
                                      key="camera_capture")
            if cam_img:
                img_bytes = cam_img.getvalue()

        districts = sorted(list(CITY_COORDS.keys()))
        # Set Ballari as the default selection for testing as requested
        pref_city = "Ballari, Karnataka"
        try:
            def_idx = districts.index(pref_city)
        except:
            def_idx = 0
            
        city_ai   = st.selectbox("🏙️ Your Current District", districts, index=def_idx, key="ai_city")
        radius_ai = st.slider("📍 Search Radius (km)", 1, 15, 5, key="ai_radius")
        scan_btn  = st.button("🔬 Analyze & Find Pharmacies",
                              use_container_width=True, type="primary")

        st.markdown("</div>", unsafe_allow_html=True)

        # ── Visual Reference Library ──
        st.markdown("### 🖼️ Tablet Reference Library")
        st.caption("Visual Knowledge Base from Kaggle Tablet Multi-Pack Dataset")
        try:
            with open("data/gold/tablet_gallery.json", "r") as f:
                gal_data = json.load(f)
            
            cols = st.columns(3)
            for i, item in enumerate(gal_data[:6]):
                with cols[i%3]:
                    # Mocking path for display - normally should handle Static files correctly in Streamlit
                    st.image("https://raw.githubusercontent.com/Antigravity/PharmaTrack/main/assets/sample_tablet.jpg", 
                             caption=item['description'][:30]+"...")
        except:
            st.info("Visual database ready. Upload a photo to begin match.")

        # ── Map Legend ──
        st.markdown("""
        <div style='margin-top:14px;font-size:.8rem;color:#8b949e;
                    background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px'>
          <b style='color:#e6edf3'>Map Legend</b><br><br>
          🟢 All medicines in stock<br>
          🟠 Partial stock<br>
          🔴 Out of stock<br>
          🟣 Your location
        </div>""", unsafe_allow_html=True)

        # ── Scenario Dataset Preview ──
        st.markdown("<br>**📋 50-Scenario Dataset**", unsafe_allow_html=True)
        try:
            sc_df = pd.read_csv(SCENARIO_PATH)
            conditions = sc_df['condition'].unique().tolist()
            chosen = st.selectbox("Quick-test scenario:", ["— pick one —"] + conditions,
                                  key="sc_pick")
            if chosen != "— pick one —":
                sc_drugs = sc_df[sc_df['condition']==chosen]['drug_name'].tolist()
                st.markdown(
                    " ".join(f"<span class='badge-yellow'>{d}</span>" for d in sc_drugs),
                    unsafe_allow_html=True)
                if st.button("🗺️ Find for this scenario", use_container_width=True):
                    st.session_state['scenario_drugs'] = sc_drugs
                    st.session_state['scenario_city']  = sc_df[sc_df['condition']==chosen]['city'].iloc[0]
        except Exception:
            st.caption("Run generate_scenarios.py first")

    with col_ai2:
        # ── Scenario quick-test injection ──
        if 'scenario_drugs' in st.session_state and st.session_state.scenario_drugs:
            sc_drugs = st.session_state.pop('scenario_drugs')
            sc_city  = st.session_state.pop('scenario_city', city_ai)
            city_final = sc_city if sc_city in CITY_COORDS else city_ai
            user_lat, user_lng = CITY_COORDS[city_final]
            st.markdown(f"<div class='alert-green'>🗺️ <b>Quick-test scenario</b> · Searching for: " +
                " ".join(f"<span class='badge-yellow'>{d}</span>" for d in sc_drugs) +
                f" in <b>{city_final}</b></div>", unsafe_allow_html=True)
            with st.spinner("🗺️ Building pharmacy map..."):
                fmap_sc, pharm_sc = build_pharmacy_map(sc_drugs, city_final, radius_ai, user_lat, user_lng)
            st_folium(fmap_sc, width=None, height=430)
            for p in pharm_sc[:6]:
                status_badge = "<span class='badge-green'>✓ FULL</span>" if p['has_all'] else "<span class='badge-red'>⚠ PARTIAL</span>"
                stock_lines = " &nbsp;·&nbsp; ".join(f"{'✅' if v>0 else '❌'} {k}:{v}" for k,v in p['stock_info'].items())
                st.markdown(f"<div class='results-card' style='border-color:{'#4df97b' if p['has_all'] else '#30363d'}'><b>{p['name']}</b> {status_badge}<br><small style='color:#8b949e'>🚗 {p['distance_km']} km &nbsp;·&nbsp; {stock_lines}</small></div>", unsafe_allow_html=True)

        elif img_bytes and api_key and scan_btn:

            # Show the captured/uploaded image
            img_disp = Image.open(io.BytesIO(img_bytes))
            source_label = "📷 Camera Capture" if input_mode == "📷 Use Camera" else "📄 Uploaded Prescription"
            st.image(img_disp, caption=source_label, use_container_width=True)

            with st.spinner("🧠 Gemini Vision analyzing image..."):
                result = call_gemini_vision(img_bytes, api_key)

            medicines_found = result.get('medicines', [])
            city_hint       = result.get('city_hint')
            confidence      = result.get('confidence', 'low')
            notes           = result.get('notes', '')

            # Use city_hint from AI if detected, else user selection
            city_final = city_hint if city_hint and city_hint in CITY_COORDS else city_ai
            user_lat, user_lng = CITY_COORDS[city_final]

            if medicines_found:
                conf_color = {'high':'#4df97b','medium':'#f9f44d','low':'#f94d4d'}.get(confidence,'#8b949e')
                meds_str   = " &nbsp;".join(
                    f"<span class='badge-yellow'>💊 {m}</span>" for m in medicines_found)

                st.markdown(f"""
                <div class='alert-green'>
                  ✅ <b>AI Detected {len(medicines_found)} medicine(s)</b>
                  &nbsp;&nbsp;<span style='color:{conf_color};font-size:.8rem'>● {confidence} confidence</span><br>
                  <div style='margin-top:10px'>{meds_str}</div>
                  <div style='margin-top:8px;font-size:.8rem;color:#8b949e'>{notes}</div>
                </div>""", unsafe_allow_html=True)

                if city_hint and city_hint in CITY_COORDS:
                    st.markdown(f"<small style='color:#b14df9'>📍 City detected from image: <b>{city_hint}</b></small>",
                                unsafe_allow_html=True)

                with st.spinner("🗺️ Loading pharmacy map with live stock data..."):
                    fmap, pharm_results = build_pharmacy_map(
                        medicines_found, city_final, radius_ai, user_lat, user_lng)

                st_folium(fmap, width=None, height=430)

                if pharm_results:
                    have_all = [p for p in pharm_results if p['has_all']]
                    partial  = [p for p in pharm_results if not p['has_all'] and p['total_stock'] > 0]

                    if have_all:
                        st.markdown(f"<div class='alert-green'>🏆 <b>{len(have_all)} pharmacies</b> have ALL {len(medicines_found)} detected medicines!</div>",
                                    unsafe_allow_html=True)

                    st.markdown(f"**📋 {len(pharm_results)} pharmacies found within {radius_ai} km of {city_final}**")

                    for p in pharm_results[:8]:
                        status_badge = "<span class='badge-green'>✓ FULL STOCK</span>" if p['has_all'] \
                                  else "<span class='badge-red'>⚠ PARTIAL</span>" if p['total_stock'] > 0 \
                                  else "<span class='badge-red'>✗ OUT OF STOCK</span>"
                        stock_lines = " &nbsp; ".join(
                            f"{'✅' if v>0 else '❌'} {k}: {v}" for k,v in p['stock_info'].items())
                        st.markdown(f"""
                        <div class='results-card' style='border-color:{"#4df97b" if p["has_all"] else "#30363d"}'>
                          <b>{p['name']}</b> &nbsp; {status_badge}<br>
                          <small style='color:#8b949e'>📍 {p['address']} &nbsp;·&nbsp; 🚗 {p['distance_km']} km</small><br>
                          <small style='color:#8b949e'>{stock_lines}</small>
                        </div>""", unsafe_allow_html=True)
                else:
                    st.warning(f"No pharmacies with these medicines found within {radius_ai} km. Try increasing radius.")

            else:
                st.markdown("""
                <div class='alert-red'>
                  ❌ <b>No medicines detected.</b> Please try:
                  <ul style='margin-top:8px;color:#8b949e'>
                    <li>A clearer image of the prescription</li>
                    <li>Ensure drug names are visible and readable</li>
                    <li>Printed prescriptions work better than handwritten</li>
                  </ul>
                </div>""", unsafe_allow_html=True)

        elif scan_btn and not api_key:
            st.warning("⚠️ Please enter your Gemini API key to use the AI scanner.")
        elif scan_btn and not uploaded:
            st.warning("⚠️ Please upload a prescription or medicine image first.")
        elif scan_btn and not api_key:
            st.warning("⚠️ Please enter your Gemini API key to use the AI scanner.")
        elif scan_btn and not img_bytes:
            st.warning("⚠️ Please capture or upload an image first.")
        else:
            DEMO_IMG = r"C:\Users\muzam\.gemini\antigravity\brain\3a0a5b38-5be9-420d-84ba-b5854dcdb7bc\sample_prescription_1777111966532.png"
            st.markdown("""
            <div style='text-align:center;padding:30px 20px 10px;color:#8b949e;'>
              <div style='font-size:1.1rem;font-weight:600;color:#b14df9;'>
                ✨ AI-Powered Prescription Scanner
              </div>
              <div style='margin-top:8px;line-height:1.8;font-size:.9rem'>
                📷 Capture with camera &nbsp;|&nbsp; 📁 Upload file<br>
                Gemini Vision reads drugs → map shows exact pharmacies
              </div>
            </div>""", unsafe_allow_html=True)
            try:
                st.image(DEMO_IMG,
                         caption="📄 Sample Prescription — Try uploading one like this!",
                         use_container_width=True)
            except Exception:
                pass
            st.markdown("<br>**📋 Or pick a scenario from the left panel to quick-test without an image.**", unsafe_allow_html=True)

# ════════════════════════════ TAB 1: STOCK ════════════════════════════════════
with tab1:
    st.markdown("### 📈 Predictive Stock Optimizer")
    st.markdown("<p style='color:#8b949e'>Linear Regression forecasting with reorder & expiry alerts</p>", unsafe_allow_html=True)

    pharmacies_df = load_pharmacies()
    pharmacy_ids  = pharmacies_df['pharmacy_id'].tolist()[:20]

    col_s1, col_s2 = st.columns([1, 3])
    with col_s1:
        selected_pharm = st.selectbox("🏥 Select Pharmacy", pharmacy_ids)
        drug_choices   = ['Insulin','Paracetamol','Amoxicillin','Azithromycin','Omeprazole',
                          'Metformin','Amlodipine','Ibuprofen','Pantoprazole','Atorvastatin']
        selected_drug  = st.selectbox("💊 Select Drug", drug_choices)
        forecast_days  = st.slider("📅 Forecast Days", 3, 14, 7)

    inv = load_inventory(selected_pharm, selected_drug)

    with col_s2:
        if inv.empty:
            st.warning("No inventory data found for this selection.")
        else:
            inv['log_date']          = pd.to_datetime(inv['log_date'])
            inv['day_ordinal']       = inv['log_date'].apply(lambda x: x.toordinal())
            inv['day_of_week']       = inv['log_date'].dt.dayofweek
            inv['is_weekend']        = (inv['day_of_week'] >= 5).astype(int)
            inv['is_festival']       = inv['log_date'].dt.day.isin([10,15,25]).astype(int)
            inv['is_chronic_drug']   = int(selected_drug in ['Insulin','Metformin','Amlodipine'])
            inv['previous_3day_avg'] = inv['sales'].shift(1).rolling(3,min_periods=1).mean().fillna(inv['sales'].mean())
            features = ['day_ordinal','day_of_week','is_weekend','is_festival','is_chronic_drug','previous_3day_avg']

            try:
                with open(MODEL_PATH, 'rb') as f: model = pickle.load(f)
                future_dates, future_preds = [], []
                last_d = inv['log_date'].iloc[-1]
                for i in range(1, forecast_days+1):
                    fd = last_d + timedelta(days=i)
                    row_ = [fd.toordinal(), fd.weekday(), int(fd.weekday()>=5),
                            int(fd.day in [10,15,25]),
                            int(selected_drug in ['Insulin','Metformin','Amlodipine']),
                            inv['sales'].iloc[-3:].mean()]
                    future_dates.append(fd)
                    future_preds.append(max(0, model.predict([row_])[0]))
            except Exception:
                future_dates = [inv['log_date'].iloc[-1]+timedelta(days=i) for i in range(1,forecast_days+1)]
                future_preds = [float(inv['sales'].mean())]*forecast_days

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=inv['log_date'], y=inv['sales'], name='Actual Sales',
                mode='lines+markers', marker=dict(color='#4dbef9',size=5), line=dict(color='#4dbef9')))
            fig.add_trace(go.Scatter(x=future_dates, y=future_preds, name='LR Forecast',
                mode='lines+markers', marker=dict(color='#f9f44d',size=6,symbol='diamond'),
                line=dict(color='#f9f44d',dash='dash')))
            fig.update_layout(
                plot_bgcolor='#161b22', paper_bgcolor='#161b22',
                font=dict(color='#e6edf3'), legend=dict(bgcolor='#0d1117'),
                xaxis=dict(gridcolor='#30363d'), yaxis=dict(gridcolor='#30363d'),
                title=dict(text=f"{selected_drug} — {forecast_days}-Day Forecast", font=dict(color='#f9f44d')),
                margin=dict(l=10,r=10,t=50,b=10))
            st.plotly_chart(fig, use_container_width=True)

            current_stock = int(inv['closing_stock'].iloc[-1])
            daily_mean    = float(np.mean(future_preds)) if future_preds else 1
            days_left     = int(current_stock/daily_mean) if daily_mean>0 else 999
            reorder_pt    = int(daily_mean*7)

            m1,m2,m3,m4 = st.columns(4)
            m1.markdown(f"<div class='metric-card'><div class='metric-value'>{current_stock}</div><div class='metric-label'>Current Stock</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='metric-card'><div class='metric-value'>{days_left}d</div><div class='metric-label'>Days to Stockout</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='metric-card'><div class='metric-value'>{int(daily_mean)}</div><div class='metric-label'>Demand/Day</div></div>", unsafe_allow_html=True)
            m4.markdown(f"<div class='metric-card'><div class='metric-value'>{reorder_pt}</div><div class='metric-label'>Reorder Point</div></div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if days_left <= 7:
                st.markdown(f"<div class='alert-red'>🚨 <b>REORDER ALERT:</b> {selected_drug} — Only <b>{days_left} days</b> remaining at {selected_pharm}!</div>", unsafe_allow_html=True)
            if days_left < 60:
                st.markdown(f"<div class='alert-orange'>⚠️ <b>EXPIRY RISK:</b> {selected_drug} — Review shelf dates.</div>", unsafe_allow_html=True)

# ════════════════════════════ TAB 2: PHARMACY FINDER ═════════════════════════
with tab2:
    st.markdown("### 🗺️ Pharmacy Finder")
    st.markdown("<p style='color:#8b949e'>Geo-spatial SQLite R-Tree · RapidFuzz typo-tolerant search</p>", unsafe_allow_html=True)

    col_f1, col_f2 = st.columns([1, 3])
    with col_f1:
        med_query = st.text_input("🔍 Search Medicine (typos OK!)", placeholder="e.g. paracetmol, insuln...")
        use_live_loc = st.checkbox("📍 Use Live Device Location (High Accuracy)")
        districts = sorted(list(CITY_COORDS.keys()))
        city_sel  = st.selectbox("🏙️ Fallback District (if GPS off)", districts, disabled=use_live_loc)
        search_all = st.checkbox("🌍 Search Anywhere in India (Unlimited Radius)")
        if search_all:
            radius_km = float('inf')
        else:
            radius_km = st.slider("📍 Search Radius (km)", 1, 100, 10)

    all_pharmacies = load_pharmacies()
    
    if use_live_loc:
        geo = get_geolocation()
        if geo:
            user_lat = geo['coords']['latitude']
            user_lng = geo['coords']['longitude']
            st.success("✅ GPS Locked")
            
            # --- Better Algorithm: R-Tree Spatial Query ---
            if radius_km != float('inf'):
                # Bounding box filter (approx 1 degree lat is ~111km)
                lat_delta = radius_km / 111.0
                lng_delta = radius_km / (111.0 * math.cos(math.radians(user_lat)))
                
                query = f"""
                    SELECT p.* FROM pharmacies p
                    JOIN pharmacy_rtree rt ON p.rowid = rt.id
                    WHERE rt.min_lat >= {user_lat - lat_delta} AND rt.max_lat <= {user_lat + lat_delta}
                      AND rt.min_lng >= {user_lng - lng_delta} AND rt.max_lng <= {user_lng + lng_delta}
                """
                city_pharms = pd.read_sql(query, get_conn())
            else:
                city_pharms = all_pharmacies
        else:
            st.warning("⚠️ Waiting for browser GPS permission...")
            user_lat, user_lng = CITY_COORDS[city_sel]
            city_pharms = all_pharmacies[all_pharmacies['city'] == city_sel]
    else:
        user_lat, user_lng = CITY_COORDS[city_sel]
        city_pharms = all_pharmacies[all_pharmacies['city'] == city_sel]

    medicines_df   = load_medicines()
    corpus = medicines_df['brand_name'].tolist() + medicines_df['generic_salt'].unique().tolist()
    corrected, fuzzy_score = med_query, 0
    if med_query:
        match = process.extractOne(med_query, corpus, scorer=fuzz.WRatio)
        if match and match[1] > 65:
            corrected, fuzzy_score = match[0], match[1]

    with col_f2:
        fmap2 = folium.Map(location=[user_lat,user_lng], zoom_start=12, tiles='CartoDB dark_matter')
        GEOJSON_PATH = os.path.join(os.path.dirname(__file__), 'data', 'gold', 'india_districts.geojson')
        if os.path.exists(GEOJSON_PATH):
            folium.GeoJson(
                GEOJSON_PATH, name="State Boundaries",
                style_function=lambda x: {'fillColor': 'transparent', 'color': '#7a828e', 'weight': 2, 'dashArray': '4, 4'}
            ).add_to(fmap2)
            
        folium.Marker([user_lat,user_lng], tooltip="📍 You are here",
                      icon=folium.Icon(color='blue',icon='user',prefix='fa')).add_to(fmap2)
        if radius_km != float('inf'):
            folium.Circle([user_lat,user_lng],radius=radius_km*1000,
                          color='#4dbef9',fill=True,fill_opacity=0.05,weight=1).add_to(fmap2)

        results2 = []
        for _, row in city_pharms.iterrows():
            dist = high_precision_distance(user_lat, user_lng, row['latitude'], row['longitude'])
            if dist > radius_km: continue
            cur = get_conn().cursor()
            cur.execute("SELECT closing_stock FROM inventory WHERE pharmacy_id=? AND drug_name=? ORDER BY log_date DESC LIMIT 1",
                        (row['pharmacy_id'], corrected))
            s = cur.fetchone(); stock = s[0] if s else 0
            color = 'green' if stock>50 else 'orange' if stock>0 else 'red'
            popup = f"<div style='font-family:Inter,sans-serif;width:160px'><b style='color:#f9f44d'>{row['name']}</b><br>📍 {round(dist,1)} km<br>💊 Stock: <b>{stock}</b></div>"
            folium.CircleMarker([row['latitude'],row['longitude']],radius=8,color=color,fill=True,
                                fill_color=color,fill_opacity=0.8,tooltip=folium.Tooltip(popup,sticky=True)).add_to(fmap2)
            results2.append({'name':row['name'],'distance_km':round(dist,2),'stock':stock,'address':row['address'],'lat':row['latitude'],'lng':row['longitude']})

        results2.sort(key=lambda x:x['distance_km'])
        st_folium(fmap2, width=None, height=400)
        if med_query and corrected!=med_query:
            st.markdown(f"<small style='color:#8b949e'>🔍 Corrected: <b style='color:#f9f44d'>{corrected}</b> (score: {fuzzy_score:.0f})</small>", unsafe_allow_html=True)
        if results2:
            radius_txt = "Anywhere in India" if radius_km == float('inf') else f"{radius_km} km"
            st.markdown(f"**Found {len(results2)} pharmacies within {radius_txt}**")
            for r in results2[:8]:
                badge = f"<span class='badge-green'>✓ {r['stock']} units</span>" if r['stock']>0 else "<span class='badge-red'>✗ Out of Stock</span>"
                maps_url = f"https://www.google.com/maps/dir/?api=1&origin={user_lat},{user_lng}&destination={r['lat']},{r['lng']}"
                dir_link = f"<a href='{maps_url}' target='_blank' style='color:#4dbef9;text-decoration:none;font-weight:600;'>🗺️ Get Directions</a>"
                st.markdown(f"<div class='results-card'><b>{r['name']}</b> &nbsp; {badge}<br><small style='color:#8b949e'>📍 {r['address']} &nbsp;·&nbsp; 🚗 {r['distance_km']} km away &nbsp;·&nbsp; {dir_link}</small></div>", unsafe_allow_html=True)

# ════════════════════════════ TAB 3: PRICE COMPARATOR ════════════════════════
with tab3:
    st.markdown("### 💰 Generic Substitution & Price Comparator")
    st.markdown("<p style='color:#8b949e'>Brand → Generic Salt → Cheaper Alternatives (NPPA/NLEM pricing)</p>", unsafe_allow_html=True)

    meds_df = load_medicines()
    brand_query = st.text_input("🔎 Enter Brand Name", placeholder="e.g. Nova-Par 500mg, Zen-Amo 250mg...")

    if brand_query:
        match = process.extractOne(brand_query, meds_df['brand_name'].tolist(), scorer=fuzz.WRatio)
        if match and match[1]>60:
            matched_brand = match[0]
            row_match    = meds_df[meds_df['brand_name']==matched_brand].iloc[0]
            input_price  = row_match['market_price']
            generic_salt = row_match['generic_salt']
            nlem_price   = row_match['nlem_price']
            st.markdown(f"<div class='results-card' style='border-color:#f9f44d'><span style='color:#f9f44d;font-size:1.1rem'>💊 {matched_brand}</span> &nbsp;&nbsp; <span class='badge-green'>{generic_salt}</span> &nbsp;&nbsp; <span class='savings-badge'>NLEM: ₹{nlem_price:.2f}</span> &nbsp;&nbsp; <span style='color:#8b949e'>Market: <b style='color:#e6edf3'>₹{input_price:.2f}</b></span></div>", unsafe_allow_html=True)
            alts = meds_df[(meds_df['generic_salt']==generic_salt)&(meds_df['brand_name']!=matched_brand)&(meds_df['market_price']<input_price)].sort_values('market_price').head(10)
            if not alts.empty:
                st.markdown(f"<div style='background:linear-gradient(90deg,#1a3d1a,#0d1117);border:1px solid #4df97b;border-radius:10px;padding:12px 20px;margin:12px 0'>💚 <b>Save up to ₹{input_price-alts['market_price'].min():.2f}</b> by switching to generic.</div>", unsafe_allow_html=True)
                rows = "".join(f"<tr><td style='padding:10px'>{r['brand_name']}</td><td style='padding:10px;color:#f9f44d'>₹{r['market_price']:.2f}</td><td style='padding:10px;color:#4df97b'>↓ {round(((input_price-r['market_price'])/input_price)*100,1)}% cheaper</td></tr>" for _,r in alts.iterrows())
                st.markdown(f"<table style='width:100%;border-collapse:collapse;background:#161b22;border-radius:12px;overflow:hidden'><thead><tr style='background:#21262d;color:#8b949e;font-size:.8rem;text-transform:uppercase;letter-spacing:1px'><th style='padding:12px;text-align:left'>Brand</th><th style='padding:12px;text-align:left'>Price (₹)</th><th style='padding:12px;text-align:left'>Savings</th></tr></thead><tbody>{rows}</tbody></table>", unsafe_allow_html=True)
            else:
                st.info("No cheaper alternatives found.")
        else:
            st.warning("No strong match found. Try from your pharmacies database.")
    else:
        st.markdown("<div style='text-align:center;padding:40px;color:#8b949e'><div style='font-size:3rem'>💊</div><div style='margin-top:12px'>Enter a brand name above to discover cheaper generics</div></div>", unsafe_allow_html=True)

# ════════════════════════════ TAB 4: DDI CHECKER ═════════════════════════════
with tab_ddi:
    st.markdown("### 🔬 Drug-Drug Interaction (DDI) Checker")
    st.markdown("<p style='color:#8b949e'>Select two drugs to check for potential clinical interactions using our ML Knowledge Base.</p>", unsafe_allow_html=True)
    
    # Load ML Model
    try:
        with open(os.path.join(os.path.dirname(__file__), 'models', 'ddi_model.pkl'), 'rb') as f:
            ddi_data = pickle.load(f)
        ddi_clf = ddi_data['classifier']
        le_drug = ddi_data['drug_encoder']
        sev_map_rev = ddi_data['severity_map_rev']
        rule_book = ddi_data['rule_book']
        all_enc_drugs = sorted(le_drug.classes_)
    except Exception:
        st.error("DDI Model not found. Please run `python src/train_ddi_model.py` first.")
        st.stop()
        
    c1, c2 = st.columns(2)
    with c1:
        drug_a = st.selectbox("💊 First Drug (Generic Salt)", all_enc_drugs, index=0)
    with c2:
        drug_b = st.selectbox("💊 Second Drug (Generic Salt)", all_enc_drugs, index=1)
        
    if st.button("🧪 Check Interaction", type="primary"):
        if drug_a == drug_b:
            st.warning("Please select two different drugs.")
        else:
            d1_enc = le_drug.transform([drug_a])[0]
            d2_enc = le_drug.transform([drug_b])[0]
            
            X_pred = np.column_stack((min(d1_enc, d2_enc), max(d1_enc, d2_enc)))
            pred_idx = ddi_clf.predict(X_pred)[0]
            severity = sev_map_rev[pred_idx]
            
            # Check for exact rule description
            desc = "No major clinical interaction documented. Monitor normally."
            pair = (drug_a.upper(), drug_b.upper())
            pair_rev = (drug_b.upper(), drug_a.upper())
            if pair in rule_book: desc = rule_book[pair]
            elif pair_rev in rule_book: desc = rule_book[pair_rev]
            elif severity == "Mild": desc = "Monitor for minor additive side effects."
            
            severities = {
                "Contraindicated": ("#f94d4d", "🚫 SEVERE / CONTRAINDICATED"),
                "Severe":          ("#f94d4d", "🚨 SEVERE INTERACTION"),
                "Moderate":        ("#f97b4d", "⚠️ MODERATE INTERACTION"),
                "Mild":            ("#f9f44d", "ℹ️ MILD INTERACTION"),
                "Safe":            ("#4df97b", "✅ SAFE (No known issues)")
            }
            color, title = severities.get(severity, ("#8b949e", severity))
            
            # Load real pharmaceutical brands logic
            try:
                with open(os.path.join(os.path.dirname(__file__), 'data', 'gold', 'salt_to_brand.json'), 'r') as fb:
                    brand_map = json.load(fb)
            except:
                brand_map = {}
            brands_a = brand_map.get(drug_a.lower(), [])
            brands_b = brand_map.get(drug_b.lower(), [])
            
            brands_html = ""
            if brands_a or brands_b:
                str_a = ", ".join(brands_a) if brands_a else f"No branded {drug_a} in API"
                str_b = ", ".join(brands_b) if brands_b else f"No branded {drug_b} in API"
                brands_html = f"""
                <div style='margin-top:20px; font-size:.9rem; color:#8b949e;'>
                  <b>🧪 Possible Medicines (Brands) containing these salts:</b><br>
                  <ul style='margin-top:8px;'>
                    <li><b>{drug_a}:</b> <span style='color:#e6edf3'>{str_a}</span></li>
                    <li><b>{drug_b}:</b> <span style='color:#e6edf3'>{str_b}</span></li>
                  </ul>
                </div>
                """
            
            st.markdown(f"""
            <div style='background:linear-gradient(135deg, #161b22, #0d1117); 
                        border:2px solid {color}; border-radius:12px; padding:24px; margin-top:20px;'>
              <h4 style='color:{color}; margin-top:0'>{title}</h4>
              <div style='font-size:1.2rem; margin:14px 0;'>
                <span style='color:#e6edf3'>{drug_a}</span> + <span style='color:#e6edf3'>{drug_b}</span>
              </div>
              <p style='color:#8b949e; line-height:1.6;font-size:1.1rem; border-top:1px solid #30363d; padding-top:14px;'>
                {desc}
              </p>
              {brands_html}
            </div>
            """, unsafe_allow_html=True)

