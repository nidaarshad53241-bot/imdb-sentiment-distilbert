# Short Project Report: Fine-Tuned DistilBERT Sentiment Classifier

**IEEE LGU Student Branch, AI/ML Domain, Final Capstone**
**Name:** Nida | **Roll No:** 223 | **Date:** December 2026

## 1. Problem
Online reviews are too many to read by hand. This project builds a text classifier that reads a movie review and predicts whether the sentiment is **Positive** or **Negative**, along with a confidence score. This is a binary text classification task in Natural Language Processing (NLP).

## 2. Dataset
I used the IMDB Large Movie Review Dataset (Maas et al., 2011) from Hugging Face Datasets. It has 25,000 training and 25,000 test reviews, evenly split between positive and negative. To keep training fast on free Colab, I used a random subset of 5,000 reviews for training and 1,000 for testing. I checked class balance and missing values, removed HTML line-break tags, and normalised whitespace.

## 3. Model
I used `distilbert-base-uncased`, a smaller and faster version of BERT that keeps most of BERT's accuracy. It is pretrained on a large text corpus, so it already understands general language. Instead of training from scratch, I **fine-tuned** it: I added a classification layer with two outputs and trained the whole model on the IMDB reviews so it learns this specific task. Text is first converted to tokens by the DistilBERT tokenizer (max length 256, with padding added per batch).

## 4. Fine-Tuning Process
| Setting | Value |
|---|---|
| Framework | Hugging Face Transformers + PyTorch |
| Epochs | 2 |
| Batch size | 16 |
| Learning rate | 2e-5 (small, so pretrained knowledge is not destroyed) |
| Weight decay | 0.01 |
| Precision | fp16 on Colab T4 GPU |

## 5. Results
Evaluated on the 1,000 held-out test reviews with scikit-learn.

| Metric | Score |
|---|---|
| Accuracy | 88.8% |
| Precision | 86.9% |
| Recall | 90.8% |
| F1-score | 88.8% |

The confusion matrix (`results/confusion_matrix.png`) shows 445 negative and 443 positive reviews classified correctly out of 1,000. The model made 67 false positives (negative reviews predicted as positive) and 45 false negatives (positive reviews predicted as negative), so it errs slightly more toward calling a review positive. This matches the higher recall (90.8%) than precision (86.9%) for the Positive class.

## 6. Application
A Gradio web app (`app.py`) lets the user type a review, press Submit, and see the predicted category with confidence scores for both classes. Screenshots are in the `screenshots/` folder.

## 7. Limitations and Future Work
- Only a subset of the dataset was used; training on all 25,000 reviews should improve results.
- Long reviews are truncated at 256 tokens.
- Sarcasm and mixed opinions can be misclassified, and the model is specialised for movie reviews.
- Future work: train on the full dataset, try a neutral class, and deploy the app on Hugging Face Spaces.

## 8. References
- Maas et al. (2011). Learning Word Vectors for Sentiment Analysis. ACL.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
- Hugging Face Transformers and Datasets documentation.
