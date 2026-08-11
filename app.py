import gradio as gr
import pandas as pd
import joblib
import traceback

# Load model
model = joblib.load("kidney_model.pkl")

# Load scaler (optional)
try:
    scaler = joblib.load("scaler.pkl")
except:
    scaler = None


def predict(
    Age,
    Gender,
    BMI,
    SystolicBP,
    DiastolicBP,
    FastingBloodSugar,
    HbA1c,
    SerumCreatinine,
    BUNLevels,
    GFR,
    ProteinInUrine,
    ACR,
    HemoglobinLevels,
    Smoking,
    AlcoholConsumption,
    PhysicalActivity,
    FamilyHistoryKidneyDisease,
    FamilyHistoryHypertension,
    FamilyHistoryDiabetes,
    Edema,
    FatigueLevels
):

    try:

        data = pd.DataFrame([{
            "Age": Age,
            "Gender": Gender,
            "BMI": BMI,
            "SystolicBP": SystolicBP,
            "DiastolicBP": DiastolicBP,
            "FastingBloodSugar": FastingBloodSugar,
            "HbA1c": HbA1c,
            "SerumCreatinine": SerumCreatinine,
            "BUNLevels": BUNLevels,
            "GFR": GFR,
            "ProteinInUrine": ProteinInUrine,
            "ACR": ACR,
            "HemoglobinLevels": HemoglobinLevels,
            "Smoking": Smoking,
            "AlcoholConsumption": AlcoholConsumption,
            "PhysicalActivity": PhysicalActivity,
            "FamilyHistoryKidneyDisease": FamilyHistoryKidneyDisease,
            "FamilyHistoryHypertension": FamilyHistoryHypertension,
            "FamilyHistoryDiabetes": FamilyHistoryDiabetes,
            "Edema": Edema,
            "FatigueLevels": FatigueLevels
        }])

        # Convert to numeric
        data = data.apply(pd.to_numeric, errors="coerce")

        # Replace missing values
        data = data.fillna(0)

        # Scale if scaler exists
        if scaler is not None:
            data = scaler.transform(data)

        probability = model.predict_proba(data)[0][1]

        threshold = 0.70

        if probability >= threshold:
            prediction = "🔴 High Risk of Kidney Disease"
        else:
            prediction = "🟢 Low Risk of Kidney Disease"

        risk = probability * 100

        if probability >= threshold:
            recommendation = """
✔ Consult a Nephrologist.

✔ Monitor Blood Pressure.

✔ Monitor Blood Sugar.

✔ Reduce Salt Intake.

✔ Drink Adequate Water.

✔ Avoid NSAIDs unless prescribed.

✔ Schedule Kidney Function Tests.
"""
        else:
            recommendation = """
✔ Maintain Healthy Diet.

✔ Exercise Regularly.

✔ Stay Hydrated.

✔ Annual Kidney Checkup.
"""

        return f"""
Prediction: {prediction}

Risk Probability: {risk:.2f}%

Recommendations:

{recommendation}
"""

    except Exception:
        return traceback.format_exc()


demo = gr.Interface(
    fn=predict,
    title="Kidney Disease Prediction AI",
    description="Predict Kidney Disease Risk using Machine Learning",
    inputs=[
        gr.Number(label="Age", value=45),
        gr.Radio([0, 1], label="Gender (0=Female, 1=Male)", value=1),
        gr.Number(label="BMI", value=25),
        gr.Number(label="Systolic BP", value=120),
        gr.Number(label="Diastolic BP", value=80),
        gr.Number(label="Fasting Blood Sugar", value=100),
        gr.Number(label="HbA1c", value=5.5),
        gr.Number(label="Serum Creatinine", value=1.0),
        gr.Number(label="BUN Levels", value=20),
        gr.Number(label="GFR", value=90),
        gr.Number(label="Protein In Urine", value=0),
        gr.Number(label="ACR", value=20),
        gr.Number(label="Hemoglobin Levels", value=14),
        gr.Radio([0, 1], label="Smoking", value=0),
        gr.Number(label="Alcohol Consumption", value=0),
        gr.Number(label="Physical Activity", value=3),
        gr.Radio([0, 1], label="Family History Kidney Disease", value=0),
        gr.Radio([0, 1], label="Family History Hypertension", value=0),
        gr.Radio([0, 1], label="Family History Diabetes", value=0),
        gr.Radio([0, 1], label="Edema", value=0),
        gr.Number(label="Fatigue Levels", value=1),
    ],
    outputs=gr.Textbox(label="Prediction"),
)

if __name__ == "__main__":
    demo.launch()