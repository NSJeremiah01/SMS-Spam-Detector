import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import (
    clean_text,
    remove_stopwords,
    stem_text,
    lemmatize_text
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "sms_spam_preprocessed.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nFirst five records:")
print(df.head())

sample_message = "Congratulations! You have won a FREE prize!!!"

print("Original:", sample_message)
print("Cleaned:", clean_text(sample_message))
print("Without stopwords:", remove_stopwords(clean_text(sample_message)))
print("Stemmed:", stem_text(clean_text(sample_message)))
print("Lemmatized:", lemmatize_text(clean_text(sample_message)))

df["processed_message"] = df["message"].apply(
  lambda text: lemmatize_text(
    remove_stopwords(clean_text(text))
  )
)

x = df["processed_message"]
y = df["label"]

x_train, x_test, y_train, y_test = train_test_split(
  x,
  y,
  test_size=0.2,
  random_state=42,
  stratify=y
)

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))

tfidf = TfidfVectorizer(
  max_features = 5000,
  ngram_range=(1, 2)
)

x_train_tfidf = tfidf.fit_transform(x_train)

x_test_tfidf = tfidf.transform(x_test)

print("TF-IDF vectorization completed!")
print("Training matrix shape:", x_train_tfidf.shape)
print("Testing matrix shape:", x_test_tfidf.shape)

svm_model = LinearSVC(
  class_weight="balanced",
  random_state=42
)

svm_model.fit(x_train_tfidf, y_train)

y_pred = svm_model.predict(x_test_tfidf)
print("Linear SVM training completed!")

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))