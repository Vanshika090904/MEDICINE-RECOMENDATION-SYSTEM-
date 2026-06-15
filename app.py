import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# --- Robust Model Loading with Auto-Retrain Fallback for Deployment ---
svc = None
le = None

def train_model_in_place():
    global svc, le
    print("--- Pickles mismatch or missing. Retraining model in-place for deployment compatibility ---")
    try:
        training_df = pd.read_csv('Training.csv')
        X = training_df.drop("prognosis", axis=1)
        Y = training_df['prognosis']
        
        le = LabelEncoder()
        Y_encoded = le.fit_transform(Y)
        
        svc = SVC(kernel='linear', probability=True, random_state=42)
        svc.fit(X, Y_encoded)
        
        # Save pickles for future startup optimization
        with open('svc.pkl', 'wb') as f:
            pickle.dump(svc, f)
        with open('le.pkl', 'wb') as f:
            pickle.dump(le, f)
        print("--- Model training completed and pickles saved successfully ---")
    except Exception as ex:
        print(f"ERROR: Failed to train model in-place: {ex}")

try:
    with open('svc.pkl', 'rb') as f:
        svc = pickle.load(f)
    with open('le.pkl', 'rb') as f:
        le = pickle.load(f)
    print("--- Loaded SVM model and Label Encoder successfully from pickles ---")
except Exception as e:
    print(f"WARNING: Pickles failed to load: {e}")
    train_model_in_place()

# Load CSV datasets
description = pd.read_csv('description.csv')
precautions = pd.read_csv('precautions_df.csv')
medications = pd.read_csv('medications.csv')
diets = pd.read_csv('diets.csv')
workout = pd.read_csv('workout_df.csv')
severity_df = pd.read_csv('Symptom-severity.csv')

# Standardize severity names
severity_df['Symptom'] = severity_df['Symptom'].str.strip()
severity_dict = dict(zip(severity_df['Symptom'], severity_df['weight']))

# Load symptoms from Training.csv columns
training_df = pd.read_csv('Training.csv')
symptoms_list = list(training_df.columns[:-1]) # exclude 'prognosis'
symptoms_dict = {sym: i for i, sym in enumerate(symptoms_list)}

# --- Precompute Diagnostic Weights (Phase 2) ---
# Formula: weight = severity_score / frequency_of_symptom_across_diseases
disease_groups = training_df.groupby('prognosis')
symptom_frequencies = {}
for sym in symptoms_list:
    count = 0
    for name, group in disease_groups:
        if group[sym].max() > 0:
            count += 1
    symptom_frequencies[sym] = max(count, 1)

diagnostic_weights = {}
for sym in symptoms_list:
    sev = severity_dict.get(sym, 1) # Default severity to 1 if not found
    freq = symptom_frequencies.get(sym, 1)
    diagnostic_weights[sym] = sev / freq

# Precompute symptom profiles for each disease
disease_symptoms_profile = {}
for name, group in disease_groups:
    active_symptoms = [sym for sym in symptoms_list if group[sym].max() > 0]
    disease_symptoms_profile[name] = active_symptoms

# Severity levels for diseases
red_flag_diseases = {
    'AIDS', 'Heart Attack', 'Tuberculosis', 'Hepatitis A', 'Hepatitis B', 
    'Hepatitis C', 'Hepatitis D', 'Hepatitis E', 'Alcoholic Hepatitis', 'Paralysis (Brain Hemorrhage)'
}
disease_severity = {}
for d in disease_symptoms_profile.keys():
    if d in red_flag_diseases:
        disease_severity[d] = 'High'
    elif d in {'Hypertension', 'Diabetes', 'GERD', 'Peptic Ulcer Disease', 'Bronchial Asthma', 'Jaundice', 'Malaria', 'Dengue', 'Typhoid', 'Pneumonia', 'Urinary Tract Infection'}:
        disease_severity[d] = 'Moderate'
    else:
        disease_severity[d] = 'Low'

# Red Flag Mandatory Symptoms
RED_FLAG_MANDATORY = {
    'AIDS': ['weight_loss', 'swelled_lymph_nodes'],
    'Heart Attack': ['chest_pain'],
    'Tuberculosis': ['chronic_cough'],
    'Hepatitis A': ['yellowish_skin', 'dark_urine'],
    'Hepatitis B': ['yellowish_skin', 'dark_urine'],
    'Hepatitis C': ['yellowish_skin'],
    'Hepatitis D': ['yellowish_skin', 'dark_urine'],
    'Hepatitis E': ['yellowish_skin', 'dark_urine'],
    'Alcoholic Hepatitis': ['yellowish_skin', 'dark_urine', 'history_of_alcohol_consumption']
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    symptom_data = []
    # Group symptoms by category for the UI
    for sym in symptoms_list:
        label = sym.replace('_', ' ').replace('  ', ' ').title()
        
        # Categorize symptoms roughly based on prefix/type
        category = 'General'
        if any(w in sym for w in ['eye', 'vision', 'pupil']):
            category = 'Eyes & Vision'
        elif any(w in sym for w in ['skin', 'rash', 'peeling', 'blister', 'pimples', 'itching', 'spotting']):
            category = 'Skin & Nails'
        elif any(w in sym for w in ['pain', 'ache', 'cramp']):
            category = 'Pain & Discomfort'
        elif any(w in sym for w in ['cough', 'breath', 'throat', 'phlegm', 'sputum', 'nose', 'sneezing', 'congestion', 'sinus']):
            category = 'Respiratory'
        elif any(w in sym for w in ['stomach', 'vomiting', 'nausea', 'appetite', 'digestion', 'abdominal', 'belly', 'diarrhoea', 'acidity', 'ulcer']):
            category = 'Digestive'
        elif any(w in sym for w in ['urine', 'micturition', 'bladder']):
            category = 'Urinary'
        elif any(w in sym for w in ['weakness', 'fatigue', 'lethargy', 'dizziness', 'balance', 'unsteadiness', 'slurred', 'coma', 'sensorium']):
            category = 'Neurological & Fatigue'
        elif any(w in sym for w in ['weight', 'sugar', 'hunger', 'thyroid']):
            category = 'Metabolic & Endocrine'
        elif any(w in sym for w in ['heart', 'pulse', 'vein', 'blood', 'palpitations']):
            category = 'Cardiovascular'
            
        symptom_data.append({
            'value': sym,
            'label': label,
            'category': category
        })
    # Sort symptoms alphabetically by label
    symptom_data = sorted(symptom_data, key=lambda x: x['label'])
    return jsonify(symptom_data)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        selected_symptoms = data.get('symptoms', [])
        
        # 1. Enforce minimum symptoms constraint
        if len(selected_symptoms) < 3:
            return jsonify({
                'status': 'insufficient_symptoms',
                'message': 'Please select at least 3 symptoms for a reliable AI diagnosis.'
            })
            
        # 2. Compute confidence scores for all diseases
        results = []
        for disease, d_symptoms in disease_symptoms_profile.items():
            matching = [s for s in selected_symptoms if s in d_symptoms]
            
            # Weighted calculation
            weighted_matching = sum(diagnostic_weights.get(s, 1.0) for s in matching)
            weighted_total = sum(diagnostic_weights.get(s, 1.0) for s in d_symptoms)
            
            confidence = (weighted_matching / weighted_total) if weighted_total > 0 else 0.0
            
            # Apply Red Flag mandatory symptoms rules
            is_red_flag = disease in red_flag_diseases
            has_mandatory = True
            if is_red_flag and disease in RED_FLAG_MANDATORY:
                mandatory_symptoms = RED_FLAG_MANDATORY[disease]
                has_mandatory = all(m in selected_symptoms for m in mandatory_symptoms)
                if not has_mandatory:
                    confidence *= 0.2
            
            # Force low confidence warning for red flag diseases with less than 4 matching symptoms
            # EXCEPT when all mandatory symptoms are present
            if is_red_flag and len(matching) < 4:
                if not has_mandatory:
                    if confidence >= 0.40:
                        confidence = 0.35 # Capped under the 40% Low Confidence threshold
                    
            results.append({
                'disease': disease,
                'confidence': confidence,
                'matching_count': len(matching),
                'matching_symptoms': matching
            })
            
        # Sort by confidence descending
        results = sorted(results, key=lambda x: x['confidence'], reverse=True)
        
        # Get Top 3 predictions
        top_3 = results[:3]
        
        top_predictions_data = []
        for item in top_3:
            dis_name = item['disease']
            conf_pct = round(item['confidence'] * 100, 1)
            
            # Categorize confidence levels
            if conf_pct < 40:
                conf_category = "Low Confidence"
                conf_color = "soft-red"
            elif conf_pct < 70:
                conf_category = "Moderate Confidence"
                conf_color = "soft-orange"
            else:
                conf_category = "High Confidence"
                conf_color = "soft-green"
                
            # Fetch lookups
            desc_row = description[description['Disease'] == dis_name]
            desc_val = desc_row['Description'].values[0] if not desc_row.empty else "No description available for this disease."
            
            prec_row = precautions[precautions['Disease'] == dis_name]
            prec_list = []
            if not prec_row.empty:
                for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
                    val = prec_row[col].values[0]
                    if pd.notna(val) and str(val).strip():
                        prec_list.append(str(val).strip().capitalize())
            if not prec_list:
                prec_list = ["No specific precautions found. Consult a physician."]
                
            med_row = medications[medications['Disease'] == dis_name]
            med_list = []
            if not med_row.empty:
                raw_meds = med_row['Medication'].values[0]
                cleaned = str(raw_meds).replace('[', '').replace(']', '').replace("'", "").replace('"', '')
                med_list = [m.strip() for m in cleaned.split(',') if m.strip()]
            if not med_list:
                med_list = ["Consult a doctor for appropriate medication."]
                
            diet_row = diets[diets['Disease'] == dis_name]
            diet_list = []
            if not diet_row.empty:
                raw_diets = diet_row['Diet'].values[0]
                cleaned = str(raw_diets).replace('[', '').replace(']', '').replace("'", "").replace('"', '')
                diet_list = [d.strip() for d in cleaned.split(',') if d.strip()]
            if not diet_list:
                diet_list = ["Maintain a balanced diet and stay hydrated."]
                
            work_rows = workout[workout['disease'] == dis_name]
            work_list = []
            if not work_rows.empty:
                for w in work_rows['workout'].values:
                    work_list.append(str(w).strip().capitalize())
            if not work_list:
                work_list = ["Consult a physician for physical activity recommendations."]
                
            top_predictions_data.append({
                'disease': dis_name,
                'confidence': conf_pct,
                'confidence_category': conf_category,
                'confidence_color': conf_color,
                'severity': disease_severity.get(dis_name, 'Low'),
                'description': desc_val,
                'precautions': prec_list,
                'medications': med_list,
                'diets': diet_list,
                'workouts': work_list,
                'matching_symptoms': [s.replace('_', ' ').title() for s in item['matching_symptoms']]
            })
            
        return jsonify({
            'status': 'success',
            'predictions': top_predictions_data,
            'low_confidence': top_predictions_data[0]['confidence'] < 50
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
