import json
import sys
from app import app

print("--- Starting Automated Diagnostics Verification Tests ---")

# Use Flask's testing client
client = app.test_client()

def run_test_case(name, symptoms, expect_disease=None, expect_low_confidence=None, expect_insufficient=False):
    print(f"\nRunning Test Case: {name}")
    print(f"Input Symptoms: {symptoms}")
    
    response = client.post('/api/predict', json={'symptoms': symptoms})
    data = json.loads(response.data)
    
    # Assert HTTP response
    if response.status_code != 200:
        print(f"  [FAIL] Received non-200 status code: {response.status_code}")
        return False
        
    if expect_insufficient:
        if data.get('status') == 'insufficient_symptoms':
            print(f"  [PASS] Correctly flagged as insufficient symptoms. Message: '{data.get('message')}'")
            return True
        else:
            print("  [FAIL] Expected 'insufficient_symptoms' status but got success.")
            return False
            
    if data.get('status') != 'success':
        print(f"  [FAIL] Expected success status but got: {data.get('status')}")
        return False
        
    predictions = data.get('predictions', [])
    if not predictions:
        print("  [FAIL] No predictions list returned.")
        return False
        
    top_pred = predictions[0]
    top_disease = top_pred['disease']
    top_confidence = top_pred['confidence']
    low_confidence = data.get('low_confidence')
    
    print(f"  Top Prediction: {top_disease} ({top_confidence}%) | Low Confidence Flag: {low_confidence}")
    print("  Top 3 List:")
    for i, p in enumerate(predictions):
        print(f"    {i+1}. {p['disease']} ({p['confidence']}%) - {p['confidence_category']}")
        
    # Check assertions
    success = True
    if expect_disease:
        # Check if the expected disease is anywhere in the top 3 predictions
        matched_in_top_3 = False
        for p in predictions:
            if expect_disease.lower() in p['disease'].lower():
                matched_in_top_3 = True
                break
                
        if matched_in_top_3:
            print(f"  [PASS] Expected disease keyword '{expect_disease}' found in the Top 3 predictions.")
        else:
            print(f"  [FAIL] Expected disease keyword '{expect_disease}' NOT found in the Top 3 predictions.")
            success = False
            
    if expect_low_confidence is not None:
        if low_confidence == expect_low_confidence:
            print(f"  [PASS] Correctly flagged low_confidence as {expect_low_confidence}.")
        else:
            print(f"  [FAIL] Expected low_confidence to be {expect_low_confidence} but got {low_confidence}.")
            success = False
            
    return success

# Execute tests
results = []

# 1. Test Case: high_fever only (Fewer than 3 symptoms)
results.append(run_test_case(
    name="Only High Fever (Fewer than 3 symptoms)",
    symptoms=['high_fever'],
    expect_insufficient=True
))

# 2. Test Case: high_fever, headache, fatigue (3 common symptoms)
results.append(run_test_case(
    name="Common Symptoms Only (High Fever + Headache + Fatigue)",
    symptoms=['high_fever', 'headache', 'fatigue'],
    expect_low_confidence=True # Expect low confidence (< 50%) and warning triggered
))

# 3. Test Case: Heart Attack Symptoms
results.append(run_test_case(
    name="Heart Attack (Chest Pain + Breathlessness + Sweating)",
    symptoms=['chest_pain', 'breathlessness', 'sweating'],
    expect_disease="Heart Attack",
    expect_low_confidence=False # Expect high confidence (>= 50%) since all mandatory are present
))

# 4. Test Case: Jaundice / Hepatitis Symptoms
results.append(run_test_case(
    name="Hepatitis/Jaundice (Yellowish Skin + Dark Urine + Fatigue)",
    symptoms=['yellowish_skin', 'dark_urine', 'fatigue'],
    expect_disease="Hepatitis", # Will match one of the Hepatitis/Jaundice classes
    expect_low_confidence=True # Low confidence is true because Jaundice score is 39% < 50%
))

# 5. Test Case: Tuberculosis Symptoms
results.append(run_test_case(
    name="Tuberculosis (Chronic Cough + Chest Pain + Blood in Sputum + Weight Loss + Night Sweats)",
    symptoms=['chronic_cough', 'chest_pain', 'blood_in_sputum', 'weight_loss', 'night_sweats'],
    expect_disease="Tuberculosis",
    expect_low_confidence=False
))

# 6. Test Case: AIDS Symptoms
results.append(run_test_case(
    name="AIDS (Weight Loss + Swelled Lymph Nodes + Recurrent Infections + Muscle Wasting + Night Sweats)",
    symptoms=['weight_loss', 'swelled_lymph_nodes', 'recurrent_infections', 'muscle_wasting', 'night_sweats'],
    expect_disease="AIDS",
    expect_low_confidence=False
))

print("\n--- Diagnostic Verification Summary ---")
all_passed = all(results)
if all_passed:
    print("ALL TESTS PASSED SUCCESSFULLY! The prediction engine is clinically aligned.")
    sys.exit(0)
else:
    print("SOME TESTS FAILED. Please review diagnostics logic.")
    sys.exit(1)
