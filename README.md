# 🛡️ SMS Threat Intelligence Suite

An interactive machine learning application for detecting SMS spam and analysing potentially suspicious message characteristics.


## 📸 Application Preview

![SMS Threat Intelligence - Model Intelligence Dashboard](img/model_intelligence.png)

*Model Intelligence dashboard showing model performance comparisons, F1-scores and selected Linear SVM results.*

## Project Overview

SMS spam and fraudulent messages remain a common form of digital communication threat. This project uses Natural Language Processing (NLP) and supervised machine learning to classify SMS messages as **Spam** or **Ham (Legitimate)**.

Beyond individual message classification, the application provides explainable model predictions, structural message forensics, bulk CSV screening and model performance insights.

## Key Features

### 1. SMS Message Analyzer
- Classifies individual SMS messages as Spam or Ham.
- Provides sample messages for quick testing.
- Displays message character and word counts.

### 2. Explainable AI
- Displays the Linear SVM decision margin.
- Identifies influential TF-IDF terms and phrases contributing to the prediction.
- Helps users understand the model's classification.

### 3. Message Forensics
Extracts supporting structural indicators, including:
- URL and link detection.
- Phone number detection.
- Currency symbol detection.
- Digit density.
- Uppercase character ratio.

### 4. Bulk SMS Screening
- Upload CSV files containing multiple SMS messages.
- Select the message column for classification.
- View Spam and Ham summaries.
- Filter classification results.
- Download the classified CSV report.

### 5. Model Intelligence
- Compares Multinomial Naive Bayes, Logistic Regression and Linear SVM.
- Displays model performance metrics.
- Presents the selected model's confusion matrix.
- Explores message length distributions and TF-IDF terms.

## Model Performance

The models were evaluated using an 80:20 stratified train-test split.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 96.32% | 100.00% | 70.31% | 82.57% |
| Logistic Regression | 96.61% | 100.00% | 72.66% | 84.16% |
| **Linear SVM** | **98.74%** | **98.32%** | **91.41%** | **94.74%** |

**Selected model:** Linear Support Vector Machine (Linear SVM).

The selected model achieved the strongest overall performance, particularly in spam recall and F1-score.

## Technology Stack

- **Programming:** Python
- **Application:** Streamlit
- **Machine Learning:** Scikit-learn
- **Text Representation:** TF-IDF
- **Data Processing:** Pandas, NumPy
- **Model Persistence:** Joblib

## Dataset

The project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository.

The processed dataset contains 5,157 unique messages:
- Ham: 4,515
- Spam: 642

## Project Structure

```text
SMS-Spam-Detector/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── sms_spam_clean.csv
│       └── sms_spam_preprocessed.csv
│
├── models/
│   ├── linear_svm_model.pki
│   └── tfidf_vectorizer.pki
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   └── 04_model_training.ipynb
│
├── src/
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SMS-Spam-Detector
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app/streamlit_app.py
```

## Limitations

- Model predictions are not guarantees that a message is safe or malicious.
- Some legitimate messages may be incorrectly classified as spam.
- New and evolving scam patterns may not be represented in the training dataset.
- Structural indicators provide supporting context and are not independent proof of fraud.
- The application is an educational machine learning demonstration, not a replacement for professional fraud detection systems.

## Future Improvements

- Expand the training dataset with more recent SMS spam examples.
- Evaluate additional classification algorithms.
- Introduce probability calibration for more meaningful confidence estimates.
- Improve detection of phishing links and emerging scam patterns.
- Explore multilingual SMS classification.

## Project Focus

**Domain:** Machine Learning, Natural Language Processing and Cybersecurity

**Objective:** Demonstrate how machine learning can support SMS spam identification and communication threat analysis.
