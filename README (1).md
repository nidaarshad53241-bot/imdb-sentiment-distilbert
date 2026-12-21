# Fine-Tuned DistilBERT Sentiment Classifier (IMDB)

Final capstone project for the **IEEE LGU Student Branch, AI/ML Domain**.

**Author:** Nida  |  **Roll No:** 223  |  **Mentors:** Abdullah Faisal, Alina Irshad

## 1. Problem Statement
Build an application that reads a movie review and classifies it as **Positive** or **Negative** using a pretrained transformer (DistilBERT) fine-tuned on a labelled dataset. The app shows the predicted category and a confidence score.

## 2. Dataset
- **Name:** IMDB Large Movie Review Dataset
- **Source:** https://huggingface.co/datasets/stanfordnlp/imdb (Maas et al., 2011, "Learning Word Vectors for Sentiment Analysis", ACL)
- **Size used:** 5,000 training reviews and 1,000 test reviews (random subsets, seed 42, of the original 25,000 / 25,000)
- **Labels:** 0 = Negative, 1 = Positive
- **Preprocessing:** removed HTML tags (`<br />`), normalised whitespace, checked for missing values and class balance, tokenised with the DistilBERT tokenizer (max length 256).

## 3. Model and Fine-Tuning
- **Base model:** `distilbert-base-uncased` (Hugging Face Transformers, PyTorch)
- **Head:** sequence classification head with 2 output labels
- **Hyperparameters:** 2 epochs, batch size 16, learning rate 2e-5, weight decay 0.01, fp16, seed 42
- **Hardware:** Google Colab T4 GPU

## 4. Results
Evaluated on the 1,000-review test subset. Also saved in `results/metrics.json`. Test loss: 0.287.

| Metric | Score |
|---|---|
| Accuracy | 88.8% |
| Precision | 86.9% |
| Recall | 90.8% |
| F1-score | 88.8% |

Confusion matrix: `results/confusion_matrix.png`

## 5. Screenshots
Add your screenshots to the `screenshots/` folder and link them here:

![App](screenshots/app.png)
![Positive prediction](screenshots/positive.png)
![Negative prediction](screenshots/negative.png)

## 6. Project Structure
```
├── notebook.ipynb      # data prep, fine-tuning, evaluation (Google Colab)
├── app.py              # Gradio interface
├── requirements.txt
├── results/            # metrics.json, confusion_matrix.png
├── screenshots/
├── REPORT.md           # short project report
└── README.md
```

## 7. Installation and Execution

### Train (Google Colab, required)
1. Open `notebook.ipynb` in Google Colab.
2. Runtime -> Change runtime type -> **T4 GPU**.
3. Runtime -> Run all. This trains the model, saves it to `sentiment_model/` and launches a Gradio demo.

### Run the app locally
```bash
git clone https://github.com/nidaarshad53241-bot/imdb-sentiment-distilbert.git
cd imdb-sentiment-distilbert
pip install -r requirements.txt
# download the model zip (see section 8), unzip it, and place the folder here as ./sentiment_model
python app.py
```
Open the local URL shown in the terminal.

## 8. Fine-Tuned Model
The model is too large for GitHub. Download it from Google Drive: https://drive.google.com/file/d/1v56yhy5D65J7-lGBhNrjNO0hwzId1yv_/view?usp=sharing
Unzip it so the folder is named `sentiment_model` next to `app.py` (or reproduce it by running the notebook).

## 9. Limitations
- Trained on a 5,000-review subset for speed; the full dataset would likely score higher.
- Reviews are truncated to 256 tokens, so long reviews lose their ending.
- Sarcasm and mixed reviews can be misclassified. The model only knows movie-review language.

## 10. Acknowledgements
- IMDB dataset: Maas et al., 2011
- DistilBERT: Sanh et al., 2019, "DistilBERT, a distilled version of BERT"
- Hugging Face Transformers and Datasets, PyTorch, scikit-learn, Gradio
