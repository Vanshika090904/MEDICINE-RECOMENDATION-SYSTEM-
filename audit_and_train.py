import pandas as pd
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import os

print("--- Starting Dataset Audit and Correction Script ---")

# 1. Standard Disease Name Mapping
standard_mapping = {
    '(vertigo) Paroymsal  Positional Vertigo': 'Benign Paroxysmal Positional Vertigo (BPPV)',
    '(vertigo) Paroymsal Positional Vertigo': 'Benign Paroxysmal Positional Vertigo (BPPV)',
    'AIDS': 'AIDS',
    'Acne': 'Acne',
    'Alcoholic hepatitis': 'Alcoholic Hepatitis',
    'Allergy': 'Allergy',
    'Arthritis': 'Arthritis',
    'Bronchial Asthma': 'Bronchial Asthma',
    'Cervical spondylosis': 'Cervical Spondylosis',
    'Chicken pox': 'Chickenpox',
    'Chronic cholestasis': 'Chronic Cholestasis',
    'Common Cold': 'Common Cold',
    'Dengue': 'Dengue',
    'Diabetes': 'Diabetes',
    'Diabetes ': 'Diabetes',
    'Dimorphic hemmorhoids(piles)': 'Hemorrhoids (Piles)',
    'Drug Reaction': 'Drug Reaction',
    'Fungal infection': 'Fungal Infection',
    'GERD': 'GERD',
    'Gastroenteritis': 'Gastroenteritis',
    'Heart attack': 'Heart Attack',
    'Hepatitis B': 'Hepatitis B',
    'Hepatitis C': 'Hepatitis C',
    'Hepatitis D': 'Hepatitis D',
    'Hepatitis E': 'Hepatitis E',
    'Hypertension': 'Hypertension',
    'Hypertension ': 'Hypertension',
    'Hyperthyroidism': 'Hyperthyroidism',
    'Hypoglycemia': 'Hypoglycemia',
    'Hypothyroidism': 'Hypothyroidism',
    'Impetigo': 'Impetigo',
    'Jaundice': 'Jaundice',
    'Malaria': 'Malaria',
    'Migraine': 'Migraine',
    'Osteoarthristis': 'Osteoarthritis',
    'Paralysis (brain hemorrhage)': 'Paralysis (Brain Hemorrhage)',
    'Peptic ulcer diseae': 'Peptic Ulcer Disease',
    'Peptic ulcer disease': 'Peptic Ulcer Disease',
    'Pneumonia': 'Pneumonia',
    'Psoriasis': 'Psoriasis',
    'Tuberculosis': 'Tuberculosis',
    'Typhoid': 'Typhoid',
    'Urinary tract infection': 'Urinary Tract Infection',
    'Varicose veins': 'Varicose Veins',
    'hepatitis A': 'Hepatitis A'
}

# 2. Medically Curated Symptoms for all 41 Diseases
disease_symptoms = {
    'Benign Paroxysmal Positional Vertigo (BPPV)': {
        'mandatory': ['spinning_movements', 'loss_of_balance'],
        'optional': ['vomiting', 'headache', 'nausea', 'unsteadiness']
    },
    'AIDS': {
        'mandatory': ['swelled_lymph_nodes', 'weight_loss', 'recurrent_infections', 'night_sweats', 'muscle_wasting'],
        'optional': ['high_fever', 'patches_in_throat', 'extra_marital_contacts']
    },
    'Acne': {
        'mandatory': ['pus_filled_pimples', 'blackheads'],
        'optional': ['skin_rash', 'scurring']
    },
    'Alcoholic Hepatitis': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes', 'dark_urine', 'history_of_alcohol_consumption'],
        'optional': ['vomiting', 'abdominal_pain', 'swelling_of_stomach', 'distention_of_abdomen', 'fluid_overload.1']
    },
    'Allergy': {
        'mandatory': ['continuous_sneezing', 'shivering', 'chills'],
        'optional': ['watering_from_eyes']
    },
    'Arthritis': {
        'mandatory': ['swelling_joints', 'painful_walking'],
        'optional': ['muscle_weakness', 'stiff_neck', 'movement_stiffness']
    },
    'Bronchial Asthma': {
        'mandatory': ['cough', 'breathlessness'],
        'optional': ['fatigue', 'high_fever', 'family_history', 'mucoid_sputum']
    },
    'Cervical Spondylosis': {
        'mandatory': ['neck_pain', 'weakness_in_limbs'],
        'optional': ['back_pain', 'dizziness', 'loss_of_balance']
    },
    'Chickenpox': {
        'mandatory': ['skin_rash', 'high_fever', 'red_spots_over_body'],
        'optional': ['itching', 'fatigue', 'lethargy', 'headache', 'loss_of_appetite', 'mild_fever', 'swelled_lymph_nodes', 'malaise']
    },
    'Chronic Cholestasis': {
        'mandatory': ['itching', 'yellowish_skin', 'yellowing_of_eyes'],
        'optional': ['vomiting', 'nausea', 'loss_of_appetite', 'abdominal_pain']
    },
    'Common Cold': {
        'mandatory': ['continuous_sneezing', 'cough', 'runny_nose', 'congestion'],
        'optional': ['chills', 'fatigue', 'high_fever', 'headache', 'swelled_lymph_nodes', 'malaise', 'phlegm', 'throat_irritation', 'redness_of_eyes', 'sinus_pressure', 'chest_pain', 'loss_of_smell', 'muscle_pain']
    },
    'Dengue': {
        'mandatory': ['high_fever', 'joint_pain', 'pain_behind_the_eyes', 'red_spots_over_body'],
        'optional': ['skin_rash', 'chills', 'vomiting', 'fatigue', 'headache', 'nausea', 'loss_of_appetite', 'back_pain', 'malaise', 'muscle_pain']
    },
    'Diabetes': {
        'mandatory': ['irregular_sugar_level', 'excessive_hunger', 'polyuria'],
        'optional': ['fatigue', 'weight_loss', 'restlessness', 'lethargy', 'blurred_and_distorted_vision', 'obesity', 'increased_appetite']
    },
    'Hemorrhoids (Piles)': {
        'mandatory': ['constipation', 'pain_in_anal_region', 'bloody_stool'],
        'optional': ['pain_during_bowel_movements', 'irritation_in_anus']
    },
    'Drug Reaction': {
        'mandatory': ['skin_rash', 'stomach_pain'],
        'optional': ['itching', 'burning_micturition', 'spotting_ urination']
    },
    'Fungal Infection': {
        'mandatory': ['itching', 'skin_rash', 'nodal_skin_eruptions'],
        'optional': ['dischromic _patches']
    },
    'GERD': {
        'mandatory': ['acidity', 'ulcers_on_tongue', 'vomiting'],
        'optional': ['stomach_pain', 'cough', 'chest_pain']
    },
    'Gastroenteritis': {
        'mandatory': ['vomiting', 'diarrhoea', 'dehydration'],
        'optional': ['sunken_eyes']
    },
    'Heart Attack': {
        'mandatory': ['chest_pain', 'breathlessness', 'sweating'],
        'optional': ['vomiting']
    },
    'Hepatitis B': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes', 'dark_urine'],
        'optional': ['itching', 'fatigue', 'lethargy', 'loss_of_appetite', 'abdominal_pain', 'yellow_urine', 'malaise', 'receiving_blood_transfusion', 'receiving_unsterile_injections']
    },
    'Hepatitis C': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes'],
        'optional': ['fatigue', 'nausea', 'loss_of_appetite', 'family_history']
    },
    'Hepatitis D': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes', 'dark_urine'],
        'optional': ['joint_pain', 'vomiting', 'fatigue', 'nausea', 'loss_of_appetite', 'abdominal_pain']
    },
    'Hepatitis E': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes', 'dark_urine', 'acute_liver_failure'],
        'optional': ['joint_pain', 'vomiting', 'fatigue', 'high_fever', 'nausea', 'loss_of_appetite', 'abdominal_pain', 'coma', 'stomach_bleeding']
    },
    'Hypertension': {
        'mandatory': ['headache', 'chest_pain', 'dizziness'],
        'optional': ['loss_of_balance', 'lack_of_concentration']
    },
    'Hyperthyroidism': {
        'mandatory': ['weight_loss', 'sweating', 'fast_heart_rate'],
        'optional': ['fatigue', 'mood_swings', 'restlessness', 'diarrhoea', 'excessive_hunger', 'muscle_weakness', 'irritability', 'abnormal_menstruation']
    },
    'Hypoglycemia': {
        'mandatory': ['sweating', 'anxiety', 'palpitations', 'drying_and_tingling_lips'],
        'optional': ['vomiting', 'fatigue', 'headache', 'nausea', 'blurred_and_distorted_vision', 'excessive_hunger', 'slurred_speech', 'irritability']
    },
    'Hypothyroidism': {
        'mandatory': ['weight_gain', 'enlarged_thyroid', 'lethargy'],
        'optional': ['fatigue', 'cold_hands_and_feets', 'mood_swings', 'dizziness', 'puffy_face_and_eyes', 'brittle_nails', 'swollen_extremeties', 'depression', 'irritability', 'abnormal_menstruation']
    },
    'Impetigo': {
        'mandatory': ['blister', 'red_sore_around_nose', 'yellow_crust_ooze'],
        'optional': ['skin_rash', 'high_fever']
    },
    'Jaundice': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes', 'dark_urine'],
        'optional': ['itching', 'vomiting', 'fatigue', 'weight_loss', 'high_fever', 'abdominal_pain']
    },
    'Malaria': {
        'mandatory': ['chills', 'high_fever', 'sweating'],
        'optional': ['vomiting', 'headache', 'nausea', 'diarrhoea', 'muscle_pain']
    },
    'Migraine': {
        'mandatory': ['headache', 'visual_disturbances', 'stiff_neck'],
        'optional': ['acidity', 'indigestion', 'blurred_and_distorted_vision', 'excessive_hunger', 'depression', 'irritability']
    },
    'Osteoarthritis': {
        'mandatory': ['joint_pain', 'swelling_joints', 'painful_walking'],
        'optional': ['neck_pain', 'knee_pain', 'hip_joint_pain']
    },
    'Paralysis (Brain Hemorrhage)': {
        'mandatory': ['weakness_of_one_body_side', 'altered_sensorium'],
        'optional': ['vomiting', 'headache']
    },
    'Peptic Ulcer Disease': {
        'mandatory': ['vomiting', 'indigestion', 'abdominal_pain'],
        'optional': ['loss_of_appetite', 'passage_of_gases', 'internal_itching']
    },
    'Pneumonia': {
        'mandatory': ['cough', 'breathlessness', 'phlegm', 'chest_pain'],
        'optional': ['chills', 'fatigue', 'high_fever', 'sweating', 'malaise', 'fast_heart_rate', 'rusty_sputum']
    },
    'Psoriasis': {
        'mandatory': ['skin_peeling', 'silver_like_dusting', 'inflammatory_nails'],
        'optional': ['skin_rash', 'joint_pain', 'small_dents_in_nails']
    },
    'Tuberculosis': {
        'mandatory': ['chronic_cough', 'chest_pain', 'blood_in_sputum', 'weight_loss', 'night_sweats'],
        'optional': ['cough', 'chills', 'vomiting', 'fatigue', 'high_fever', 'breathlessness', 'sweating', 'loss_of_appetite', 'mild_fever', 'yellowing_of_eyes', 'swelled_lymph_nodes', 'malaise', 'phlegm']
    },
    'Typhoid': {
        'mandatory': ['high_fever', 'abdominal_pain', 'toxic_look_(typhos)'],
        'optional': ['chills', 'vomiting', 'fatigue', 'headache', 'nausea', 'constipation', 'diarrhoea', 'belly_pain']
    },
    'Urinary Tract Infection': {
        'mandatory': ['burning_micturition', 'continuous_feel_of_urine', 'bladder_discomfort'],
        'optional': ['foul_smell_of urine']
    },
    'Varicose Veins': {
        'mandatory': ['swollen_legs', 'prominent_veins_on_calf'],
        'optional': ['fatigue', 'cramps', 'bruising', 'obesity', 'swollen_blood_vessels']
    },
    'Hepatitis A': {
        'mandatory': ['yellowish_skin', 'yellowing_of_eyes', 'dark_urine'],
        'optional': ['joint_pain', 'vomiting', 'nausea', 'loss_of_appetite', 'abdominal_pain', 'diarrhoea', 'mild_fever', 'muscle_pain']
    }
}

# 3. Read base columns and add new symptoms
df_base = pd.read_csv('Training.csv')
symptoms_columns = list(df_base.columns[:-1])

new_symptoms = ['recurrent_infections', 'night_sweats', 'chronic_cough']
for sym in new_symptoms:
    if sym not in symptoms_columns:
        symptoms_columns.append(sym)

# Ensure all symptoms in our curated list are in symptoms_columns
for disease, lists in disease_symptoms.items():
    for sym in lists['mandatory'] + lists['optional']:
        if sym not in symptoms_columns:
            symptoms_columns.append(sym)

print(f"Total symptoms count in the corrected dataset: {len(symptoms_columns)}")

# 4. Generate Corrected balanced Training.csv
rows = []
np.random.seed(42)

for disease, lists in disease_symptoms.items():
    mandatory_set = set(lists['mandatory'])
    optional_list = lists['optional']
    
    # We generate exactly 120 rows per disease
    for _ in range(120):
        row_dict = {sym: 0 for sym in symptoms_columns}
        # Mandatory are always 1
        for sym in mandatory_set:
            row_dict[sym] = 1
            
        # Optional are randomly set to 1 with 50% probability
        for sym in optional_list:
            if np.random.rand() > 0.5:
                row_dict[sym] = 1
                
        row_dict['prognosis'] = disease
        rows.append(row_dict)

df_corrected = pd.DataFrame(rows)
df_corrected.to_csv('Training.csv', index=False)
print("Saved corrected Training.csv successfully!")

# 5. Standardize other metadata files
metadata_files = {
    'description.csv': 'Disease',
    'diets.csv': 'Disease',
    'precautions_df.csv': 'Disease',
    'workout_df.csv': 'disease'
}

for filename, colname in metadata_files.items():
    if os.path.exists(filename):
        df_meta = pd.read_csv(filename)
        df_meta[colname] = df_meta[colname].map(lambda x: standard_mapping.get(x, x.strip() if isinstance(x, str) else x))
        df_meta.to_csv(filename, index=False)
        print(f"Standardized disease names in {filename}")

# 6. Correct medications.csv and resolve shift
medication_data = {
    'Fungal Infection': "['Antifungal Cream', 'Fluconazole (Prescription Required)', 'Terbinafine (Prescription Required)', 'Clotrimazole', 'Ketoconazole']",
    'Allergy': "['Antihistamines', 'Decongestants', 'Epinephrine (Prescription Required)', 'Corticosteroids (Prescription Required)', 'Immunotherapy']",
    'GERD': "['Proton Pump Inhibitors (PPIs) (Prescription Required)', 'H2 Blockers', 'Antacids', 'Prokinetics (Prescription Required)', 'Sucralfate (Prescription Required)']",
    'Chronic Cholestasis': "['Ursodeoxycholic acid (Prescription Required)', 'Cholestyramine (Prescription Required)', 'Methotrexate (Prescription Required)', 'Corticosteroids (Prescription Required)', 'Liver transplant']",
    'Drug Reaction': "['Antihistamines', 'Epinephrine (Prescription Required)', 'Corticosteroids (Prescription Required)', 'Symptomatic supportive care']",
    'Peptic Ulcer Disease': "['Antibiotics (Prescription Required)', 'Proton Pump Inhibitors (PPIs) (Prescription Required)', 'H2 Blockers', 'Antacids', 'Cytoprotective agents']",
    'AIDS': "['Antiretroviral drugs (Prescription Required)', 'Protease inhibitors (Prescription Required)', 'Integrase inhibitors (Prescription Required)', 'Entry inhibitors (Prescription Required)', 'Fusion inhibitors (Prescription Required)']",
    'Diabetes': "['Insulin (Prescription Required)', 'Metformin (Prescription Required)', 'Sulfonylureas (Prescription Required)', 'DPP-4 inhibitors (Prescription Required)', 'GLP-1 receptor agonists (Prescription Required)']",
    'Gastroenteritis': "['Oral Rehydration Salts (ORS)', 'Antiemetic drugs (Prescription Required)', 'Antidiarrheal drugs', 'IV fluids', 'Probiotics']",
    'Bronchial Asthma': "['Bronchodilators (Prescription Required)', 'Inhaled corticosteroids (Prescription Required)', 'Leukotriene modifiers (Prescription Required)', 'Mast cell stabilizers', 'Anticholinergics']",
    'Hypertension': "['Antihypertensive medications (Prescription Required)', 'Diuretics (Prescription Required)', 'Beta-blockers (Prescription Required)', 'ACE inhibitors (Prescription Required)', 'Calcium channel blockers (Prescription Required)']",
    'Migraine': "['Analgesics (e.g. Ibuprofen)', 'Triptans (Prescription Required)', 'Ergotamine derivatives (Prescription Required)', 'Preventive medications (Prescription Required)', 'Biofeedback']",
    'Cervical Spondylosis': "['Pain relievers (NSAIDs)', 'Muscle relaxants (Prescription Required)', 'Physical therapy', 'Neck braces', 'Corticosteroids (Prescription Required)']",
    'Paralysis (Brain Hemorrhage)': "['Blood pressure control (Prescription Required)', 'Clot-dissolving medications (Prescription Required)', 'Anticonvulsants (Prescription Required)', 'Physical therapy', 'Occupational therapy']",
    'Jaundice': "['IV fluids', 'Medications for itching', 'Antiviral medications (Prescription Required)', 'Symptomatic support', 'Liver transplant']",
    'Malaria': "['Antimalarial drugs (Prescription Required)', 'Antipyretics', 'Antiemetic drugs (Prescription Required)', 'IV fluids']",
    'Chickenpox': "['Antiviral drugs (Prescription Required)', 'Pain relievers', 'Calamine lotion', 'Antihistamines']",
    'Dengue': "['Antipyretics (Acetaminophen)', 'IV fluids', 'Pain relievers (Avoid Aspirin/NSAIDs)', 'Supportive care']",
    'Typhoid': "['Antibiotics (Prescription Required)', 'Antipyretics', 'IV fluids', 'Supportive care']",
    'Hepatitis A': "['Symptomatic supportive care', 'IV fluids', 'Rest', 'Nutritional support', 'Vaccination']",
    'Hepatitis B': "['Antiviral drugs (Prescription Required)', 'IV fluids', 'Symptomatic support', 'Liver transplant']",
    'Hepatitis C': "['Antiviral drugs (Prescription Required)', 'Symptomatic support', 'Liver transplant']",
    'Hepatitis D': "['Antiviral drugs (Prescription Required)', 'IV fluids', 'Symptomatic support', 'Liver transplant']",
    'Hepatitis E': "['Symptomatic supportive care', 'IV fluids', 'Rest', 'Nutritional support', 'Liver transplant']",
    'Alcoholic Hepatitis': "['Alcohol cessation support', 'Corticosteroids (Prescription Required)', 'Nutritional support', 'IV fluids', 'Liver transplant']",
    'Tuberculosis': "['Isoniazid (Prescription Required)', 'Rifampin (Prescription Required)', 'Ethambutol (Prescription Required)', 'Pyrazinamide (Prescription Required)', 'Vitamin B6']",
    'Common Cold': "['Antipyretics (Paracetamol)', 'Decongestants', 'Cough suppressants', 'Antihistamines', 'Pain relievers']",
    'Pneumonia': "['Antibiotics (Prescription Required)', 'Antiviral drugs (Prescription Required)', 'Cough suppressants', 'IV fluids', 'Oxygen therapy']",
    'Hemorrhoids (Piles)': "['Laxatives', 'Pain relieving ointments', 'Warm sitz baths', 'Cold compresses', 'High-fiber diet']",
    'Heart Attack': "['Aspirin', 'Nitroglycerin (Prescription Required)', 'Beta-blockers (Prescription Required)', 'Calcium channel blockers (Prescription Required)', 'Thrombolytic drugs (Prescription Required)']",
    'Varicose Veins': "['Compression stockings', 'Exercise', 'Elevating the legs', 'Sclerotherapy (Prescription Required)', 'Laser treatments']",
    'Hypothyroidism': "['Levothyroxine (Prescription Required)']",
    'Hyperthyroidism': "['Antithyroid medications (Prescription Required)', 'Beta-blockers (Prescription Required)', 'Radioactive iodine', 'Thyroid surgery']",
    'Hypoglycemia': "['Glucose tablets', 'Candy or fruit juice', 'Glucagon injection (Prescription Required)', 'IV dextrose (Prescription Required)']",
    'Osteoarthritis': "['Pain relievers (NSAIDs)', 'Exercise', 'Hot and cold packs', 'Joint protection', 'Physical therapy']",
    'Arthritis': "['NSAIDs', 'Disease-modifying antirheumatic drugs (DMARDs) (Prescription Required)', 'Biologics (Prescription Required)', 'Corticosteroids (Prescription Required)', 'Physical therapy']",
    'Benign Paroxysmal Positional Vertigo (BPPV)': "['Vestibular rehabilitation', 'Canalith repositioning maneuvers', 'Medications for nausea', 'Home exercises']",
    'Acne': "['Topical Benzoyl Peroxide', 'Topical Salicylic acid', 'Antibiotics (Prescription Required)', 'Isotretinoin (Prescription Required)']",
    'Urinary Tract Infection': "['Antibiotics (Prescription Required)', 'Urinary analgesics (e.g. Phenazopyridine)', 'Hydration', 'Probiotics']",
    'Psoriasis': "['Topical corticosteroids (Prescription Required)', 'Phototherapy', 'Systemic medications (Prescription Required)', 'Biologics (Prescription Required)', 'Coal tar']",
    'Impetigo': "['Topical antibiotics (e.g. Mupirocin) (Prescription Required)', 'Oral antibiotics (Prescription Required)', 'Antiseptics', 'Warm compresses']"
}

df_meds = pd.DataFrame(list(medication_data.items()), columns=['Disease', 'Medication'])
df_meds.to_csv('medications.csv', index=False)
print("Saved corrected medications.csv successfully!")

# 7. Update Symptom-severity.csv
df_sev = pd.read_csv('Symptom-severity.csv')
df_sev['Symptom'] = df_sev['Symptom'].str.strip()

sev_dict = dict(zip(df_sev['Symptom'], df_sev['weight']))
new_sev_weights = {
    'recurrent_infections': 5,
    'night_sweats': 4,
    'chronic_cough': 5
}
for sym, w in new_sev_weights.items():
    if sym not in sev_dict:
        df_sev = pd.concat([df_sev, pd.DataFrame([{'Symptom': sym, 'weight': w}])], ignore_index=True)
df_sev.to_csv('Symptom-severity.csv', index=False)
print("Saved updated Symptom-severity.csv successfully!")

# 8. Retrain the SVC model and save pickles
print("Retraining the Support Vector Classifier (SVC)...")
dataset = pd.read_csv("Training.csv")
X = dataset.drop("prognosis", axis=1)
Y = dataset['prognosis']

le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

svc = SVC(kernel='linear', probability=True, random_state=42)
svc.fit(X, Y_encoded)

with open('svc.pkl', 'wb') as f:
    pickle.dump(svc, f)
with open('le.pkl', 'wb') as f:
    pickle.dump(le, f)

print("SVM model retrained and saved as svc.pkl and le.pkl!")
print("--- Dataset Audit and Training Completed Successfully ---")
