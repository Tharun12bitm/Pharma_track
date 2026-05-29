import sys
import os
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pharmacy_locator import PharmacyLocator
from stock_predictor import StockPredictor
from price_comparator import PriceComparator

def test_pharmacy_locator(capsys):
    locator = PharmacyLocator()
    start = time.time()
    res = locator.search(28.6139, 77.2090, 15.0, "paracetamol")
    end = time.time()
    
    latency_ms = (end - start) * 1000
    with capsys.disabled():
        print(f"\n[BENCHMARK] Pharmacy locator lookup: {latency_ms:.2f} ms")
            
    assert "query_corrected" in res
    assert latency_ms < 150 # allow CI buffer

    explanation = locator.explain(res, 'EN')
    assert "Found" in explanation
    locator.close()

def test_stock_predictor():
    predictor = StockPredictor()
    res = predictor.predict('PH_0001', 'Paracetamol', days=2)
    assert "error" in res or "days_to_stockout" in res
    predictor.close()
    
def test_price_comparator():
    comp = PriceComparator()
    res = comp.get_equivalents('FakeBrand')
    assert "error" in res
    comp.close()
