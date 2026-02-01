# Step 2: Load and use the model in Gradio (app.py)
import gradio as gr
import joblib

# Load model and labels
model = joblib.load("model.joblib")
target_names = joblib.load("labels.joblib")

# Define prediction function
def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    features = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(features)[0]
    return target_names[prediction]

# Gradio Interface
gr.Interface(
    fn=predict_species,
    inputs=[
        gr.Number(label="Sepal Length (cm)"),
        gr.Number(label="Sepal Width (cm)"),
        gr.Number(label="Petal Length (cm)"),
        gr.Number(label="Petal Width (cm)")
    ],
    outputs=gr.Label(label="Predicted Species")
).launch()

