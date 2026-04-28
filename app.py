import gradio as gr
import pandas as pd
import pickle
import numpy as np

with open("medical_insurance.pkl", "rb") as f:
    model = pickle.load(f)

def predict_charges(age, sex, bmi, children, smoker, region):
    
    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    ]], columns=[
        'age', 'sex', 'bmi', 'children', 'smoker', 'region'
    ])
    
    prediction = model.predict(input_df)[0]
    
    return f"Estimated Medical Cost: ${prediction:.2f}"

inputs = [
    gr.Number(label="Age", value=25),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI", value=25.0),
    gr.Slider(0, 5, step=1, label="Number of Children"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
]

app = gr.Interface(
    fn=predict_charges,
    inputs=inputs,
    outputs="text",
    title="Medical Insurance Cost Predictor"
)

app.launch(share=True)