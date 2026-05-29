import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

OUTPUT_DIR = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold"
MODEL_DIR = "C:/Users/muzam/Desktop/PharmaTrackor/models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. Synthesize DDI Knowledge Dataset ──
print("🧬 Synthesizing DDI Guidelines Dataset...")

# Known critical interactions for commonly prescribed Indian medications
ddi_rules = [
    ("Sildenafil", "Nitrates", "Contraindicated", "Fatal drop in blood pressure."),
    ("Atorvastatin", "Clarithromycin", "Severe", "Increased risk of rhabdomyolysis (muscle breakdown)."),
    ("Warfarin", "Aspirin", "Severe", "High risk of gastrointestinal and intracranial bleeding."),
    ("Insulin", "Beta Blockers", "Moderate", "Can mask symptoms of hypoglycemia (low blood sugar)."),
    ("Metformin", "Iodinated Contrast", "Severe", "Risk of lactic acidosis; pause metformin before imaging."),
    ("Ibuprofen", "Lisinopril", "Moderate", "Reduced antihypertensive effect and risk of kidney injury."),
    ("Methotrexate", "Trimethoprim", "Severe", "Increased bone marrow suppression toxicity."),
    ("Levothyroxine", "Calcium Carbonate", "Moderate", "Calcium binds to thyroxine, reducing absorption. Separate by 4 hours."),
    ("Ciprofloxacin", "Theophylline", "Moderate", "Cipro inhibits theophylline metabolism leading to toxicity."),
    ("Spironolactone", "Potassium Supplements", "Contraindicated", "Risk of fatal hyperkalemia (high potassium)."),
    ("Amoxicillin", "Methotrexate", "Moderate", "Penicillins can decrease renal clearance of methotrexate."),
    ("Paracetamol", "Alcohol", "Severe", "Increased risk of hepatotoxicity (liver damage)."),
    ("Omeprazole", "Clopidogrel", "Moderate", "Omeprazole may reduce the antiplatelet effect of clopidogrel."),
    ("Azithromycin", "Amiodarone", "Severe", "Increased risk of QT prolongation and fatal arrhythmias."),
    ("Lithium", "Hydrochlorothiazide", "Severe", "Diuretics reduce lithium clearance causing toxicity.")
]

def generate_synthetic_ddi(num_samples=5000):
    np.random.seed(42)
    salts = ['Paracetamol', 'Amoxicillin', 'Azithromycin', 'Omeprazole', 'Pantoprazole', 
         'Metformin', 'Amlodipine', 'Ibuprofen', 'Ciprofloxacin', 'Atorvastatin',
         'Cetirizine', 'Losartan', 'Aspirin', 'Levothyroxine', 'Glimepiride', 'Sildenafil',
         'Nitrates', 'Clarithromycin', 'Warfarin', 'Insulin', 'Beta Blockers', 'Lisinopril',
         'Calcium Carbonate', 'Theophylline', 'Spironolactone', 'Clopidogrel', 'Amiodarone']
    
    data = []
    # Inject exact rules
    for _ in range(num_samples // 4):
        rule = np.random.choice(len(ddi_rules))
        d1, d2, sev, desc = ddi_rules[rule]
        # Randomly swap d1 and d2
        if np.random.rand() > 0.5:
            d1, d2 = d2, d1
        data.append([d1, d2, sev, desc])
    
    # Inject "Safe" common combinations
    safe_pairs = [
        ("Paracetamol", "Amoxicillin"), ("Cetirizine", "Paracetamol"),
        ("Amlodipine", "Atorvastatin"), ("Omeprazole", "Paracetamol"),
        ("Metformin", "Atorvastatin")
    ]
    for _ in range(num_samples // 4):
        d1, d2 = safe_pairs[np.random.randint(len(safe_pairs))]
        if np.random.rand() > 0.5:
            d1, d2 = d2, d1
        data.append([d1, d2, "Safe", "No major clinical interaction documented."])
    
    # Completely random pairings assumed Safe/Mild unless they match a rule
    rule_keys = set()
    for d1,d2,sev,desc in ddi_rules:
        rule_keys.add(frozenset([d1,d2]))
        
    for _ in range(num_samples // 2):
        d1 = np.random.choice(salts)
        d2 = np.random.choice(salts)
        pair = frozenset([d1, d2])
        if d1 == d2: continue
        if pair not in rule_keys:
            if np.random.rand() > 0.9:
                sev = "Mild"
                desc = "Monitor for minor additive side effects."
            else:
                sev = "Safe"
                desc = "No major clinical interaction documented."
            data.append([d1, d2, sev, desc])

    df = pd.DataFrame(data, columns=['drug1', 'drug2', 'severity', 'description'])
    return df

df_ddi = generate_synthetic_ddi(10000)
df_ddi.drop_duplicates(subset=['drug1', 'drug2'], keep='first', inplace=True)
csv_path = os.path.join(OUTPUT_DIR, 'ddi_interactions.csv')
df_ddi.to_csv(csv_path, index=False)
print(f"✅ Generated {len(df_ddi)} interaction rules -> {csv_path}")

# ── 2. Train DDI ML Model ──
print("🧠 Training Knowledge Classifier...")

# Encode Drugs to numeric inputs
all_drugs = pd.concat([df_ddi['drug1'], df_ddi['drug2']]).unique()
le_drug = LabelEncoder()
le_drug.fit(all_drugs)

df_ddi['d1_enc'] = le_drug.transform(df_ddi['drug1'])
df_ddi['d2_enc'] = le_drug.transform(df_ddi['drug2'])

# Target Variable mappings manually ranked
severity_map = {"Safe": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Contraindicated": 4}
df_ddi['target'] = df_ddi['severity'].map(severity_map)

# Feature matrix: ensure order invariance by using min/max
# (Since Drug A + Drug B is same as Drug B + Drug A)
X = np.column_stack((
    np.minimum(df_ddi['d1_enc'], df_ddi['d2_enc']),
    np.maximum(df_ddi['d1_enc'], df_ddi['d2_enc'])
))
y = df_ddi['target']

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)

print("🎯 Accuracy on internal dataset:")
print(classification_report(y, clf.predict(X), target_names=list(severity_map.keys()), zero_division=0))

# ── 3. Serialize Model and Encoders ──
model_export = {
    'classifier': clf,
    'drug_encoder': le_drug,
    'severity_map_rev': {v:k for k,v in severity_map.items()},
    # Save the exact descriptions for known interactions
    'rule_book': {(r['drug1'].upper(), r['drug2'].upper()): r['description'] for _, r in df_ddi.iterrows()}
}

model_path = os.path.join(MODEL_DIR, 'ddi_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(model_export, f)
print(f"📦 DDI Knowledge Model saved -> {model_path}")
