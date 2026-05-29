import sqlite3
import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import pickle

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'pharmatrack.db')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

class StockPredictor:
    def __init__(self, db_path: str = DB_PATH):
        self.conn = sqlite3.connect(db_path)
        os.makedirs(MODELS_DIR, exist_ok=True)
        self.model_path = os.path.join(MODELS_DIR, 'linear_stock.pkl')

    def _prepare_data(self, pharmacy_id: str, drug_name: str) -> pd.DataFrame:
        query = 'SELECT log_date, sales FROM inventory WHERE pharmacy_id = ? AND drug_name = ? ORDER BY log_date ASC'
        df = pd.read_sql(query, self.conn, params=(pharmacy_id, drug_name))
        if df.empty: return df
        df['log_date'] = pd.to_datetime(df['log_date'])
        df['day_ordinal'] = df['log_date'].apply(lambda x: x.toordinal())
        return df

    def train_model(self, pharmacy_id: str, drug_name: str):
        df = self._prepare_data(pharmacy_id, drug_name)
        if len(df) < 5: return None
        X = df[['day_ordinal']].values
        y = df['sales'].values
        model = LinearRegression().fit(X, y)
        with open(self.model_path, 'wb') as f:
            pickle.dump(model, f)
        return model

    def predict(self, pharmacy_id: str, drug_name: str, days: int = 7) -> dict:
        df = self._prepare_data(pharmacy_id, drug_name)
        if df.empty: return {"error": "No data found"}

        cur = self.conn.cursor()
        cur.execute("SELECT closing_stock FROM inventory WHERE pharmacy_id=? AND drug_name=? ORDER BY log_date DESC LIMIT 1", (pharmacy_id, drug_name))
        r = cur.fetchone()
        current_stock = r[0] if r else 0

        try:
            with open(self.model_path, 'rb') as f:
                model = pickle.load(f)
        except Exception:
            model = self.train_model(pharmacy_id, drug_name)

        if not model: return {"error": "Model training failed"}

        last_date = df['log_date'].iloc[-1]
        t_sales = 0
        forecasts = []
        for i in range(1, days + 1):
            td = last_date + timedelta(days=i)
            pred = max(0, int(model.predict([[td.toordinal()]])[0]))
            t_sales += pred
            forecasts.append({"date": td.strftime('%Y-%m-%d'), "predicted_sales": pred})

        daily_mean = t_sales / days if days > 0 else 1
        days_to_stockout = int(current_stock / daily_mean) if daily_mean > 0 else 999
        reorder_point = int(daily_mean * 7)
        
        return {
            "pharmacy_id": pharmacy_id, "drug_name": drug_name,
            "current_stock": current_stock, "days_to_stockout": days_to_stockout,
            "reorder_point": reorder_point, "expiry_alert": days_to_stockout < 60,
            "reorder_needed": current_stock <= reorder_point
        }

    def close(self):
        self.conn.close()
