import pandas as pd
import random, os

OUTPUT = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold/prescription_scenarios.csv"

# ── All possible drug scenarios in Indian hospitals ────────────────────────
SCENARIOS = [
  # (condition, drugs[], severity, patient_type, city)
  ("Fever",               ["Paracetamol","Ibuprofen"],                     "Mild",     "Adult",    "Hyderabad"),
  ("Fever",               ["Paracetamol"],                                 "Mild",     "Child",    "Delhi"),
  ("Typhoid",             ["Ciprofloxacin","Azithromycin"],                "Moderate", "Adult",    "Mumbai"),
  ("UTI",                 ["Ciprofloxacin","Nitrofurantoin"],              "Moderate", "Female",   "Bangalore"),
  ("Chest Infection",     ["Amoxicillin","Azithromycin"],                  "Moderate", "Elderly",  "Chennai"),
  ("COPD",                ["Salbutamol","Ipratropium","Prednisolone"],     "Severe",   "Elderly",  "Delhi"),
  ("Pneumonia",           ["Amoxicillin","Azithromycin","Paracetamol"],   "Severe",   "Adult",    "Mumbai"),
  ("Type 2 Diabetes",     ["Metformin","Glimepiride"],                     "Chronic",  "Adult",    "Hyderabad"),
  ("Type 1 Diabetes",     ["Insulin","Metformin"],                         "Severe",   "Adult",    "Bangalore"),
  ("Hypertension",        ["Amlodipine","Losartan"],                       "Chronic",  "Elderly",  "Chennai"),
  ("Hypertension",        ["Amlodipine","Metoprolol","Losartan"],         "Severe",   "Elderly",  "Delhi"),
  ("High Cholesterol",    ["Atorvastatin"],                                "Chronic",  "Adult",    "Mumbai"),
  ("Heart Disease",       ["Aspirin","Atorvastatin","Amlodipine"],        "Severe",   "Elderly",  "Hyderabad"),
  ("Hypothyroidism",      ["Levothyroxine"],                               "Chronic",  "Female",   "Bangalore"),
  ("Acid Reflux/GERD",    ["Pantoprazole","Domperidone"],                  "Mild",     "Adult",    "Chennai"),
  ("Peptic Ulcer",        ["Omeprazole","Amoxicillin","Clarithromycin"],  "Moderate", "Adult",    "Delhi"),
  ("Skin Allergy",        ["Cetirizine","Prednisolone"],                   "Mild",     "Adult",    "Mumbai"),
  ("Dengue",              ["Paracetamol"],                                 "Moderate", "Adult",    "Hyderabad"),
  ("Malaria",             ["Chloroquine","Primaquine"],                    "Severe",   "Adult",    "Mumbai"),
  ("Tuberculosis",        ["Isoniazid","Rifampicin","Pyrazinamide"],      "Severe",   "Adult",    "Delhi"),
  ("Asthma",              ["Salbutamol","Budesonide"],                     "Moderate", "Child",    "Bangalore"),
  ("Migraine",            ["Sumatriptan","Ibuprofen"],                     "Moderate", "Adult",    "Chennai"),
  ("Depression",          ["Sertraline","Clonazepam"],                    "Moderate", "Adult",    "Delhi"),
  ("Anxiety",             ["Alprazolam","Escitalopram"],                   "Mild",     "Adult",    "Mumbai"),
  ("Epilepsy",            ["Valproate","Phenytoin"],                       "Severe",   "Adult",    "Hyderabad"),
  ("Anemia",              ["Ferrous Sulfate","Folic Acid"],               "Mild",     "Female",   "Bangalore"),
  ("Vitamin Deficiency",  ["Vitamin D3","Calcium Carbonate"],             "Mild",     "Elderly",  "Chennai"),
  ("Osteoporosis",        ["Calcium Carbonate","Alendronate"],            "Chronic",  "Elderly",  "Delhi"),
  ("Arthritis",           ["Ibuprofen","Methotrexate"],                   "Chronic",  "Elderly",  "Mumbai"),
  ("Gout",                ["Allopurinol","Colchicine"],                   "Moderate", "Male",     "Hyderabad"),
  ("Kidney Stones",       ["Tamsulosin","Ibuprofen"],                     "Moderate", "Adult",    "Bangalore"),
  ("Chronic Kidney Dis.", ["Losartan","Furosemide","Calcium Carbonate"], "Severe",   "Elderly",  "Chennai"),
  ("Post-Op Recovery",    ["Amoxicillin","Ibuprofen","Omeprazole"],       "Moderate", "Adult",    "Delhi"),
  ("Dengue Prevention",   ["Paracetamol","ORS"],                           "Mild",     "Child",    "Mumbai"),
  ("Diarrhea",            ["Metronidazole","ORS","Zinc"],                 "Mild",     "Child",    "Hyderabad"),
  ("Jaundice",            ["Ursodeoxycholic Acid","Vitamin B Complex"],   "Moderate", "Adult",    "Bangalore"),
  ("COVID-19",            ["Paracetamol","Vitamin C","Azithromycin"],     "Moderate", "Adult",    "Chennai"),
  ("HIV/ART",             ["Tenofovir","Lamivudine","Efavirenz"],         "Severe",   "Adult",    "Mumbai"),
  ("Cancer Pain",         ["Morphine","Paracetamol","Ondansetron"],       "Severe",   "Elderly",  "Hyderabad"),
  ("Chemo Side Effects",  ["Ondansetron","Dexamethasone","Omeprazole"],   "Severe",   "Adult",    "Delhi"),
  ("Pregnancy",           ["Folic Acid","Iron","Calcium"],                "Prophyl",  "Female",   "Bangalore"),
  ("Pre-Eclampsia",       ["Methyldopa","Aspirin","Calcium"],             "Severe",   "Female",   "Chennai"),
  ("Neonatal Jaundice",   ["Phenobarbitone"],                              "Severe",   "Infant",   "Hyderabad"),
  ("Child Fever + Cough", ["Paracetamol","Amoxicillin","Salbutamol"],    "Mild",     "Child",    "Delhi"),
  ("Ear Infection",       ["Amoxicillin","Ciprofloxacin Drops"],          "Mild",     "Child",    "Mumbai"),
  ("Eye Infection",       ["Ciprofloxacin Eye Drops","Chloramphenicol"], "Mild",     "Adult",    "Bangalore"),
  ("Dental Pain",         ["Ibuprofen","Amoxicillin","Metronidazole"],   "Mild",     "Adult",    "Chennai"),
  ("Snake Bite",          ["Anti-Snake Venom","Diazepam"],               "Emergency","Adult",    "Hyderabad"),
  ("Poisoning/OD",        ["Activated Charcoal","Atropine"],             "Emergency","Adult",    "Mumbai"),
  ("Sepsis",              ["Ceftriaxone","Metronidazole","Norepinephrine"],"Emergency","Adult",   "Delhi"),
]

rows = []
for i, (cond, drugs, sev, ptype, city) in enumerate(SCENARIOS):
    for drug in drugs:
        rows.append({
            "scenario_id":  f"SC_{i+1:03d}",
            "condition":    cond,
            "drug_name":    drug,
            "severity":     sev,
            "patient_type": ptype,
            "city":         city,
            "is_chronic":   1 if sev in ["Chronic","Prophyl"] else 0,
            "is_emergency": 1 if sev == "Emergency" else 0,
        })

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
df.to_csv(OUTPUT, index=False)
print(f"✅ Saved {len(df)} rows across {len(SCENARIOS)} scenarios → {OUTPUT}")
print(df.groupby('condition').size().head(10))
