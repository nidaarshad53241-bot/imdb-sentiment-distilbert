"""Gradio demo for the fine-tuned DistilBERT sentiment classifier.

Run:  python app.py
Set MODEL_PATH to a local folder (default: sentiment_model) or a Hugging Face
Hub id such as "YOUR_USERNAME/imdb-distilbert-sentiment".
"""
import os

import gradio as gr
from transformers import pipeline

MODEL_PATH = os.environ.get("MODEL_PATH", "sentiment_model")

clf = pipeline("text-classification", model=MODEL_PATH, top_k=None)


def predict(text: str):
    if not text or not text.strip():
        return {}
    scores = clf(text, truncation=True, max_length=256)[0]
    return {s["label"]: float(s["score"]) for s in scores}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=4, label="Enter a movie review"),
    outputs=gr.Label(num_top_classes=2, label="Prediction (with confidence)"),
    title="IMDB Sentiment Classifier (fine-tuned DistilBERT)",
    description="Type a review and the model predicts Positive or Negative.",
    examples=[
        "The movie was amazing and I really enjoyed it.",
        "Terrible plot, awful acting, a complete waste of time.",
    ],
)

if __name__ == "__main__":
    demo.launch()
