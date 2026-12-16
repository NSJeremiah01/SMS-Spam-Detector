
from pathlib import Path
import joblib
import re

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model paths
MODEL_PATH = BASE_DIR / "models" / "linear_svm_model.pki"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pki"

# Load original trained model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


def predict_sms(message):
    """Classify an SMS message as spam or ham."""

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid SMS message.")

    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)[0]

    return prediction


def explain_sms(message, top_n=5):
    """Explain the strongest TF-IDF contributions to a prediction."""

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid SMS message.")

    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)[0]
    decision = float(model.decision_function(message_vector)[0])

    # LinearSVC decision score is positive for classes_[1]
    direction = 1 if prediction == model.classes_[1] else -1

    contributions = (
        message_vector.multiply(model.coef_).toarray()[0]
        * direction
    )

    feature_names = vectorizer.get_feature_names_out()

    top_indices = contributions.argsort()[::-1]

    explanations = []

    for index in top_indices:

        if contributions[index] <= 0:
            break

        explanations.append({
            "term": feature_names[index],
            "contribution": round(float(contributions[index]), 4)
        })

        if len(explanations) >= top_n:
            break

    return {
        "prediction": prediction,
        "decision_margin": abs(decision),
        "explanations": explanations
    }
    


def analyze_sms_structure(message):
    """Extract structural characteristics from an SMS message."""

    # URLs
    urls = re.findall(
        r"(?:https?://\S+|www\.\S+|\b[\w.-]+\.(?:com|net|org|ng|co)\b)",
        message,
        flags=re.IGNORECASE
    )

    # Phone numbers and shortcodes
    phone_numbers = re.findall(
        r"(?<!\w)(?:\+?\d[\d\s().-]{5,}\d)(?!\w)",
        message
    )

    # Currency symbols
    currencies = re.findall(r"[₦$£€]", message)

    # Digit density
    digit_count = sum(char.isdigit() for char in message)
    digit_density = (
        round((digit_count / len(message)) * 100, 2)
        if message else 0
    )

    # Uppercase ratio (alphabetic characters only)
    letters = [char for char in message if char.isalpha()]
    uppercase_count = sum(char.isupper() for char in letters)

    uppercase_ratio = (
        round((uppercase_count / len(letters)) * 100, 2)
        if letters else 0
    )

    return {
        "character_count": len(message),
        "word_count": len(message.split()),
        "url_count": len(urls),
        "urls": urls,
        "phone_count": len(phone_numbers),
        "phone_numbers": phone_numbers,
        "currency_symbols": sorted(set(currencies)),
        "digit_count": digit_count,
        "digit_density": digit_density,
        "uppercase_ratio": uppercase_ratio
    }

