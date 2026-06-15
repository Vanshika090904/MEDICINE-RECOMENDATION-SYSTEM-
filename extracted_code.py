import pandas as pd

dataset = pd.read_csv("Training.csv")

dataset.head()

dataset.shape

dataset['prognosis'].unique()

len(dataset['prognosis'].unique())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

X = dataset.drop("prognosis", axis=1)
Y = dataset['prognosis']

X

Y

le = LabelEncoder()
le.fit(Y)
Y = le.transform(Y)

Y

X_train,X_test,Y_train,Y_test = train_test_split(X,Y, test_size=0.3, random_state=20)

X_train.shape,X_test.shape,Y_train.shape,Y_test.shape

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np



# Create synthetic classification dataset
X, Y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)


# Split into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)



# Create a dictionary to store models
models = {
    "SVC": SVC(kernel='linear'),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "KNeighbors": KNeighborsClassifier(n_neighbors=5),
    "MultinomialNB": MultinomialNB()
}


# Loop through models and evaluate
for model_name, model in models.items():
    try:
        # Train model
        model.fit(X_train, Y_train)

        # Test model
        predictions = model.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(Y_test, predictions)

        # Calculate confusion matrix
        cm = confusion_matrix(Y_test, predictions)

        print(f"{model_name} accuracy : {accuracy:.4f}")
        print(f"{model_name} Confusion Matrix:")
        print(np.array2string(cm, separator=','))

    except Exception as e:
        print(f"{model_name} failed: {e}")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Create smaller figure with tighter layout
fig, axes = plt.subplots(2, 2, figsize=(8, 6))  # Smaller figure size
axes = axes.flatten()

# Reuse your models dictionary
models = {
    "SVC": SVC(kernel='linear'),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "KNeighbors": KNeighborsClassifier(n_neighbors=5)
}

# Plot confusion matrix for each model
for idx, (model_name, model) in enumerate(models.items()):
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    cm = confusion_matrix(Y_test, preds)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False, square=True)
    axes[idx].set_title(model_name, fontsize=10)
    axes[idx].set_xlabel('Predicted', fontsize=8)
    axes[idx].set_ylabel('Actual', fontsize=8)
    axes[idx].tick_params(axis='both', labelsize=8)

plt.tight_layout(pad=2.0)
plt.show()


import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Store accuracy results
accuracy_scores = {}

# Reuse models (adding MultinomialNB if you want to scale later)
models = {
    "SVC": SVC(kernel='linear'),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "KNeighbors": KNeighborsClassifier(n_neighbors=5)
}

# Calculate and store accuracy for each model
for name, model in models.items():
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(Y_test, preds)
    accuracy_scores[name] = acc

# Plotting
plt.figure(figsize=(8, 5))
bars = plt.bar(accuracy_scores.keys(), accuracy_scores.values(), color='skyblue')
plt.title('Model Accuracy Comparison', fontsize=14)
plt.ylabel('Accuracy', fontsize=12)
plt.ylim(0.75, 1.0)

# Add accuracy values above bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.005, f"{yval:.2f}", ha='center', fontsize=10)

plt.tight_layout()
plt.show()


# Assuming accuracy_scores dictionary is already filled
average_accuracy = sum(accuracy_scores.values()) / len(accuracy_scores)
print(f"Average Accuracy of All Models: {average_accuracy:.4f}")


print("Model Accuracy Summary:")
for model_name, acc in accuracy_scores.items():
    print(f"{model_name:<20}: {acc:.4f}")
print(f"\nCombined (Average) Accuracy: {average_accuracy:.4f}")


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split



# Encode the target variable
le = LabelEncoder()
Y_encoded = le.fit_transform(Y)
Y_categorical = to_categorical(Y_encoded)


import matplotlib.pyplot as plt


# Plot training & validation accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Plot training & validation loss
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Define model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(1, activation='sigmoid')
])

# Compile model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Fit model
history = model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=20)

# Now you can plot
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


svc = SVC(kernel = 'linear')
svc.fit(X_train, Y_train)
Ypred = svc.predict(X_test)
accuracy_score(Y_test, Ypred)

#load model
import pickle
svc = pickle.load(open("svc.pkl",'rb'))

print("Predicted Label:", svc.predict(X_test.iloc[0].values.reshape(1, -1)))
print("Actual Label:", Y_test[0])




# test 2
print("Predicted Label :", svc.predict(X_test.iloc[10].values.reshape(1,-1)))
print("Actual Label :", Y_test[10])

sym_des = pd.read_csv('symtoms_df.csv')
sym_des

precautions = pd.read_csv('precautions_df.csv')
precautions

workout = pd.read_csv('workout_df.csv')
workout

description = pd.read_csv('description.csv')
description

medications = pd.read_csv('medications.csv')
medications

diets = pd.read_csv('diets.csv')
diets

diets

np.zeros(10)

#---------------------------------------------------------------------
# customer and helping functions
#---------------------------helper functions--------------------------

def helper(dis):
    descr = description[description['Disease'] == dis]['Description']
    descr = " ".join([w for w in descr])
    
    pre = precautions[precautions['Disease'] == dis][['Precaution_1' , 'Precaution_2' , 'Precaution_3' , 'Precaution_4']]
    pre = [col for col in pre.values]

    med = medications[medications['Disease'] == dis]['Medication']
    med =[med for med in med.values]

    die = diets[diets['Disease'] == dis]['Diet']
    die = [die for die in die.values]

    wrkout = workout[workout['disease'] == dis] ['workout']
    return descr,pre,med,die,wrkout


symptoms_dict = { 'itching': 0,	'skin_rash': 1,	'nodal_skin_eruptions': 2,	'continuous_sneezing': 3,	'shivering': 4,	'chills': 5, 'joint_pain': 6, 'stomach_pain': 7, 'acidity': 8,	'ulcers_on_tongue': 9, 'muscle_wasting': 10, 'vomiting': 11, 'burning_micturition': 12, 'spotting_urination': 13, 'fatigue': 14, 'weight_gain': 15, 'anxiety': 16, 'cold_hands_and_feets': 17, 'mood_swings': 18, 'weight_loss': 19, 'restlessness': 20, 'lethargy': 21, 'patches_in_throat': 22, 'irregular_sugar_level': 23, 'cough': 24, 'high_fever': 25, 'sunken_eyes': 26, 'breathlessness': 27, 'sweating': 28, 'dehydration': 29, 'indigestion': 30, 'headache': 31, 'yellowish_skin': 32, 'dark_urine': 33, 'nausea': 34, 'loss_of_appetite': 35, 'pain_behind_the_eyes': 36, 'back_pain': 37, 'constipation': 38, 'abdominal_pain': 39, 'diarrhoea': 40, 'mild_fever': 41, 'yellow_urine': 42, 'yellowing_of_eyes': 43, 'acute_liver_failure': 44, 'fluid_overload': 45, 'swelling_of_stomach': 46, 'swelled_lymph_nodes': 47, 'malaise': 48, 'blurred_and_distorted_vision': 49, 'phlegm': 50, 'throat_irritation': 51, 'redness_of_eyes': 52, 'sinus_pressure': 53, 'runny_nose': 54, 'congestion': 55, 'chest_pain': 56, 'weakness_in_limbs': 57, 'fast_heart_rate': 58, 'pain_during_bowel_movements': 59, 'pain_in_anal_region': 60, 'bloody_stool': 61, 'irritation_in_anus': 62, 'neck_pain': 63, 'dizziness': 64, 'cramps': 65, 'bruising': 66, 'obesity': 67, 'swollen_legs': 68, 'swollen_blood_vessels': 69, 'puffy_face_and_eyes': 70, 'enlarged_thyroid': 71, 'brittle_nails': 72, 'swollen_extremeties': 73, 'excessive_hunger': 74, 'extra_marital_contacts': 75, 'drying_and_tingling_lips': 76, 'slurred_speech': 77, 'knee_pain': 78, 'hip_joint_pain': 79, 'muscle_weakness': 80, 'stiff_neck': 81, 'swelling_joints': 82, 'movement_stiffness': 83, 'spinning_movements': 84, 'loss_of_balance': 85, 'unsteadiness': 86, 'weakness_of_one_body_side': 87, 'loss_of_smell': 88, 'bladder_discomfort': 89, 'foul_smaell_of_urine': 90, 'continuous_feel_of_urine': 91, 'passage_of_gases': 92, 'internal_itching': 93, 'toxic_look_(typhos)': 95, 'depression': 96, 'irritability': 97, 'muscle_pain': 98, 'altered_sensorium': 99, 'red_spots_over_body': 100, 'belly_pain': 101, 'abnormal_menstruation': 102, 'dischromic_patches': 103, 'watering_from_eyes': 104, 'increased_appetite': 105, 'polyuria': 106, 'family_history': 107, 'mucoid_sputum': 108, 'rusty_sputum': 109, 'lack_of_concentration': 110, 'visual_disturbances': 111, 'receiving_blood_transfusion': 112, 'receiving_unsterile_injections': 113, 'coma': 114, 'stomach_bleeding': 115, 'distention_of_abdomen': 116, 'history_of_alcohol_consumption': 117, 'fluid_overload': 118, 'blood_in_sputum': 119, 'prominent_veins_on_calf': 120, 'palpitations': 121, 'painful_walking': 122, 'pus_filled_pimples': 123, 'blackheads': 124, 'scurring': 125, 'skin_peeling': 126, 'silver_like_dusting': 127, 'small_dents_in_nails': 128, 'inflammatory_nails': 129, 'blister': 130, 'red_sore_around_nose': 131, 'yellow_crust_ooze': 132, 'prognosis': 133 }
diseases_list = {15: 'Fungal infection', 4: 'Allergy', 16: 'GRED', 9: 'Chronic cholestasis', 14: 'Drug Reaction', 33: 'Peptic ulcer disease', 1: 'AIDS', 12: 'Diabetes', 17: 'Gastroenteritis', 6: 'Bronchial Asthma', 23: 'Hypertension', 30: 'Migraine', 7: 'Cervical spondylosis', 32: 'Paralysis (brain hemorrhage)', 28: 'Jaundice', 29: 'Malaria', 8: 'Chicken pox', 11: 'Dengue', 37: 'Typhoid', 40: 'hepatitis A', 19: 'Hepatitis B', 20: 'Hepatitis C', 21: 'Hepatitis D', 22: 'Hepatitis E', 0: '(vertigo) Paroymsal  Positional Vertigo', 2: 'Acne', 38: 'Urinary tract infection', 35: 'Psoriasis', } #'Impetigo'
                 
#model prediction function
def get_predicted_value(patient_symptoms):
    input_vector = np.zeros(len(symptoms_dict))

    for item in patient_symptoms:
        input_vector[symptoms_dict[item]] = 1
    return diseases_list[svc.predict([input_vector])[0]]


# 'Alcoholic hepatitis', 'Tuberculosis', 'Common Cold', 'Pneumonia',  'Dimorphic hemmorhoids(piles)', 'Heart attack', 'Varicose veins',    'Hypothyroidism', 'Hyperthyroidism', 'Hypoglycemia',     'Osteoarthristis', 'Arthritis',
                 

# test 1:
symptoms = input("Enter your symptoms.........")
user_symptoms = [s.strip() for s in symptoms.split(',')]
user_symptoms = [sym.strip("[]'") for sym in user_symptoms]
predicted_disease = get_predicted_value(user_symptoms)
descr,pre,med,die,wrkout = helper(predicted_disease)

# results
print("======================================Predicted Disease=============================")
print(predicted_disease)
print("=====================================Description===================================")
print(descr)
print("=====================================Precations==================================")
i = 1
for p_i in pre[0]:
    print(i, ": ",p_i)
    i += 1

print("===================================Medications================================")
i = 1
for m_i in med:
    print(i, ": ",m_i)
    i += 1


print("======================================Workout=================================")
i = 1
for w_i in wrkout:
    print(i, ": ",w_i)
    i += 1

print("=========================================Diet===============================")
i = 1
for d in die:
    print(i, ": ",d)
    i += 1




















