
import streamlit as st
import sys
from pathlib import Path
import pandas as pd


# Project Configuration

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.predict import (
    predict_sms,
    explain_sms,
    analyze_sms_structure,
    vectorizer
)



st.set_page_config(
    page_title="SMS Threat Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)



# Custom Styling


st.markdown("""
<style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263247;
    }

    .main-title {
        font-size: 32px;
        font-weight: 750;
        color: #F8FAFC;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 14px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 20px;
        font-weight: 650;
        color: #F1F5F9;
        margin-top: 15px;
    }

    .metric-card {
        background: #151F32;
        border: 1px solid #263750;
        border-radius: 12px;
        padding: 18px;
    }

    .metric-label {
        color: #94A3B8;
        font-size: 13px;
    }

    .metric-value {
        color: #F8FAFC;
        font-size: 25px;
        font-weight: 700;
        margin-top: 5px;
    }

    .stButton > button {
        border-radius: 8px;
        border: 1px solid #334155;
        background-color: #172338;
        color: #E2E8F0;
        min-height: 42px;
    }

    .stButton > button:hover {
        border-color: #38BDF8;
        color: #38BDF8;
    }

    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        border: none;
        color: white;
    }

    .footer {
        color: #64748B;
        font-size: 12px;
        text-align: center;
        padding-top: 30px;
    }
</style>
""", unsafe_allow_html=True)



# Sidebar Navigation

with st.sidebar:

    st.markdown("## 🛡️ SMS Intelligence")

    st.caption("THREAT DETECTION PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Message Analyzer",
            "Bulk Screening",
            "Model Intelligence",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### MODEL STATUS")
    st.success("Linear SVM: Active")

    st.caption("TF-IDF feature extraction enabled.")

    st.divider()

    st.caption("SMS Threat Intelligence Suite")
    st.caption("Machine Learning & NLP")



# Message Analyzer

if page == "Message Analyzer":

    st.markdown(
        '<div class="main-title">SMS Threat Analyzer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analyze SMS messages and identify potential spam threats '
        'using machine learning.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Try a test scenario</div>',
        unsafe_allow_html=True
    )

    # Sample messages
    samples = {
        "Prize / Lottery Scam":
            "Congratulations! You have won a free prize. Call now!",

        "Bank Phishing":
            "URGENT! Your bank account has been suspended. "
            "Click this link immediately to verify your details.",

        "Casual Friend Chat":
            "Hey, are we still meeting tomorrow? Let me know.",

        "Legitimate OTP":
            "Your verification code is 482913. Do not share it with anyone."
    }

    def load_sample(message):
        st.session_state.sms_input = message

    sample_columns = st.columns(4)

    for column, (name, sample) in zip(sample_columns, samples.items()):
        with column:
            st.button(
                name,
                key=f"sample_{name}",
                use_container_width=True,
                on_click=load_sample,
                args=(sample,)
            )

    st.markdown("### Enter SMS message")

    message = st.text_area(
        "Paste or type your SMS below",
        placeholder="Enter the SMS message you want to analyze...",
        height=150,
        key="sms_input"
    )

    analyze = st.button(
        "🔍 Analyze Message",
        type="primary",
        use_container_width=True
    )

    if analyze:

        if not message.strip():
            st.warning("Please enter an SMS message first.")

        else:
            try:
                prediction = predict_sms(message)
                explanation = explain_sms(message)
                structure = analyze_sms_structure(message)

                st.divider()
                st.markdown("### Analysis Result")

                result_columns = st.columns(3)

                with result_columns[0]:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">CLASSIFICATION</div>
                            <div class="metric-value">
                                {"🚨 SPAM" if prediction == "spam" else "🛡️ HAM"}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with result_columns[1]:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">CHARACTER COUNT</div>
                            <div class="metric-value">{len(message)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with result_columns[2]:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">WORD COUNT</div>
                            <div class="metric-value">{len(message.split())}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                if prediction == "spam":
                    st.error(
                        "Potential spam detected. Exercise caution "
                        "before responding or clicking links."
                    )
                else:
                    st.success(
                        "The model classified this message as legitimate (HAM)."
                    )

                st.caption(
                    "Classification is a model prediction, not a guarantee "
                    "that a message is safe or malicious."
                )
                
                
                # Explainable AI
                
                # Explainable AI
                st.markdown("### 🧠 Why did the model make this prediction?")

                st.metric(
                    "SVM Decision Margin",
                    f"{explanation['decision_margin']:.4f}"
                )

                st.caption(
                    "This is the absolute SVM decision score, not a probability."
                )

                if explanation["explanations"]:

                    st.markdown("**Top contributing words and phrases**")

                    explanation_df = pd.DataFrame(
                        explanation["explanations"]
                    )

                    st.bar_chart(
                        explanation_df.set_index("term")["contribution"],
                        horizontal=True
                    )

                else:
                    st.info("No significant contributing terms were found.")

                # Structural and Metadata Forensics
                st.divider()
                st.markdown("### 🔬 Message Forensics")

                forensic_cols = st.columns(4)

                forensic_metrics = [
                    ("URLs Detected", structure["url_count"]),
                    ("Phone Numbers", structure["phone_count"]),
                    ("Digit Density", f'{structure["digit_density"]}%'),
                    ("Uppercase Ratio", f'{structure["uppercase_ratio"]}%')
                ]

                for col, (label, value) in zip(
                    forensic_cols, forensic_metrics
                ):
                    with col:
                        st.metric(label, value)

                st.markdown("**Additional message characteristics**")

                st.write(
                    f'Currency symbols: '
                    f'{", ".join(structure["currency_symbols"]) if structure["currency_symbols"] else "None detected"}'
                )

                st.write(f'Digit count: {structure["digit_count"]}')

                if structure["urls"]:
                    st.warning(
                        f'URLs found: {", ".join(structure["urls"])}'
                    )

                if structure["phone_numbers"]:
                    st.info(
                        f'Possible phone numbers: '
                        f'{", ".join(structure["phone_numbers"])}'
                    )

            except Exception as error:
                st.error(f"Prediction failed: {error}")



            except Exception as error:
                st.error(f"Prediction failed: {error}")
        
        
        
      
                # Structural and Metadata Forensics
                st.divider()
                st.markdown("### 🔬 Message Forensics")

                forensic_cols = st.columns(4)

                forensic_metrics = [
                    ("URLs Detected", structure["url_count"]),
                    ("Phone Numbers", structure["phone_count"]),
                    ("Digit Density", f'{structure["digit_density"]}%'),
                    ("Uppercase Ratio", f'{structure["uppercase_ratio"]}%')
                ]

                for col, (label, value) in zip(
                    forensic_cols, forensic_metrics
                ):
                    with col:
                        st.metric(label, value)

                st.markdown("**Additional message characteristics**")

                st.write(
                    f'Currency symbols: '
                    f'{", ".join(structure["currency_symbols"]) if structure["currency_symbols"] else "None detected"}'
                )

                st.write(f'Digit count: {structure["digit_count"]}')

                if structure["urls"]:
                    st.warning(f'URLs found: {", ".join(structure["urls"])}')

                if structure["phone_numbers"]:
                    st.info(
                        f'Possible phone numbers: '
                        f'{", ".join(structure["phone_numbers"])}'
                    )


    


# Other Applications Pages



elif page == "Bulk Screening":

    st.markdown("## 📂 Bulk SMS Screening")
    st.write("Upload a CSV file to classify multiple SMS messages.")

    uploaded_file = st.file_uploader(
        "Upload SMS dataset (CSV)",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            if df.empty or len(df.columns) == 0:
                st.warning("The uploaded CSV is empty.")

            else:
                st.success(f"Uploaded successfully: {len(df)} records")

                message_column = st.selectbox(
                    "Select the column containing SMS messages",
                    df.columns
                )

                if st.button(
                    "🚀 Classify All Messages",
                    type="primary",
                    use_container_width=True
                ):

                    results = df.copy()

                    messages = results[message_column].fillna("").astype(str)

                    results["Prediction"] = [
                        predict_sms(msg) if msg.strip() else "empty"
                        for msg in messages
                    ]

                    results["Prediction"] = results["Prediction"].str.upper()

                    spam_count = (results["Prediction"] == "SPAM").sum()
                    ham_count = (results["Prediction"] == "HAM").sum()
                    empty_count = (results["Prediction"] == "EMPTY").sum()

                    st.session_state.bulk_results = results

                if "bulk_results" in st.session_state:

                    results = st.session_state.bulk_results

                    spam_count = (results["Prediction"] == "SPAM").sum()
                    ham_count = (results["Prediction"] == "HAM").sum()
                    empty_count = (results["Prediction"] == "EMPTY").sum()

                    st.divider()
                    st.markdown("### 📊 Screening Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Messages", len(results))
                    col2.metric("Spam Detected", spam_count)
                    col3.metric("Legitimate Messages", ham_count)

                    if empty_count:
                        st.warning(f"{empty_count} empty messages were skipped.")

                    st.markdown("### Spam vs Ham Distribution")

                    chart_data = pd.DataFrame({
                        "Category": ["SPAM", "HAM"],
                        "Messages": [spam_count, ham_count]
                    })

                    st.bar_chart(
                        chart_data.set_index("Category")
                    )

                    st.markdown("### Classified Messages")

                    filter_option = st.selectbox(
                        "Filter messages",
                        ["All Messages", "Spam Only", "Ham Only", "Empty"]
                    )

                    if filter_option == "Spam Only":
                        filtered = results[results["Prediction"] == "SPAM"]

                    elif filter_option == "Ham Only":
                        filtered = results[results["Prediction"] == "HAM"]

                    elif filter_option == "Empty":
                        filtered = results[results["Prediction"] == "EMPTY"]

                    else:
                        filtered = results

                    st.dataframe(
                        filtered,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Classified CSV",
                        data=csv_data,
                        file_name="sms_screening_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:
            st.error(f"Could not process CSV file: {error}")



elif page == "Model Intelligence":

    st.markdown("## 📊 Model Intelligence")
    st.write("Explore model performance and the SMS dataset.")

    # Model performance from the original training notebook
    st.markdown("### 🏆 Model Performance Leaderboard")

    leaderboard = pd.DataFrame({
        "Model": [
            "Multinomial Naive Bayes",
            "Logistic Regression",
            "Linear SVM"
        ],
        "Accuracy (%)": [96.32, 96.61, 98.74],
        "Spam Precision (%)": [100.00, 100.00, 98.32],
        "Spam Recall (%)": [70.31, 72.66, 91.41],
        "Spam F1-Score (%)": [82.57, 84.16, 94.74]
    })

    st.dataframe(
        leaderboard,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model F1-Score Comparison")

    st.bar_chart(
        leaderboard.set_index("Model")["Spam F1-Score (%)"]
    )

    st.success(
        "Selected model: Linear SVM — 98.74% accuracy "
        "and 94.74% spam F1-score."
    )

    # Confusion matrix comparison
    st.markdown("### Confusion Matrix — Selected Linear SVM")

    confusion = pd.DataFrame(
        [[902, 2], [11, 117]],
        index=["Actual Ham", "Actual Spam"],
        columns=["Predicted Ham", "Predicted Spam"]
    )

    st.dataframe(confusion, use_container_width=True)

    st.caption(
        "The model correctly classified 902 ham and 117 spam messages. "
        "It produced 2 false positives and 11 false negatives."
    )

    st.divider()

    # Corpus exploration
    st.markdown("### 🔎 SMS Corpus Explorer")

    DATA_PATH = (
        BASE_DIR / "data" / "processed" / "sms_spam_preprocessed.csv"
    )

    try:
        corpus = pd.read_csv(DATA_PATH)

        corpus["message_length"] = corpus["message"].fillna("").str.len()
        corpus["word_count"] = (
            corpus["message"].fillna("").str.split().str.len()
        )

        total_messages = len(corpus)
        spam_total = (corpus["label"] == "spam").sum()
        ham_total = (corpus["label"] == "ham").sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Messages", total_messages)
        col2.metric("Spam Messages", spam_total)
        col3.metric("Ham Messages", ham_total)

        st.markdown("### Message Length Distribution")

        length_data = corpus[["label", "message_length"]].copy()

        length_data["Length Range"] = pd.cut(
            length_data["message_length"],
            bins=[0, 40, 80, 120, 160, 200, float("inf")],
            labels=[
                "0–40", "41–80", "81–120",
                "121–160", "161–200", "200+"
            ]
        )

        length_distribution = (
            length_data.groupby(
                ["Length Range", "label"],
                observed=False
            )
            .size()
            .unstack(fill_value=0)
        )

        st.bar_chart(length_distribution)

        st.markdown("### Top 15 TF-IDF Terms and Phrases")

        corpus_messages = corpus["message"].fillna("").astype(str)

        tfidf_matrix = vectorizer.transform(corpus_messages)

        mean_scores = tfidf_matrix.mean(axis=0).A1
        feature_names = vectorizer.get_feature_names_out()

        top_indices = mean_scores.argsort()[-15:][::-1]

        top_terms = pd.DataFrame({
            "Term / Phrase": feature_names[top_indices],
            "Mean TF-IDF Score": mean_scores[top_indices]
        })

        st.bar_chart(
            top_terms.set_index("Term / Phrase")
        )

        st.dataframe(
            top_terms,
            use_container_width=True,
            hide_index=True
        )

    except Exception as error:
        st.error(f"Could not load corpus insights: {error}")

    
    


elif page == "About Project":

    st.markdown("## 🛡️ About SMS Threat Intelligence")
    st.write(
        "An intelligent SMS screening platform that combines "
        "machine learning, natural language processing and "
        "message forensics to identify potential spam threats."
    )

    st.divider()

    st.markdown("### 🎯 Project Overview")

    st.write("""
    SMS Threat Intelligence was developed to demonstrate how
    machine learning can support the identification of spam
    messages and potentially suspicious communication patterns.

    The application uses a Linear Support Vector Machine (SVM)
    classifier with TF-IDF feature extraction, trained on the
    SMS Spam Collection dataset.
    """)

    st.markdown("### ⚙️ Technology Stack")

    technologies = {
        "Programming Language": "Python",
        "Application Framework": "Streamlit",
        "Machine Learning": "Scikit-learn",
        "Text Representation": "TF-IDF",
        "Classification Algorithm": "Linear SVM",
        "Data Processing": "Pandas, NumPy",
        "Visualisation": "Streamlit Charts"
    }

    for technology, tool in technologies.items():
        st.markdown(f"**{technology}:** {tool}")

    st.divider()

    st.markdown("### 📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "98.74%")
    col2.metric("Spam Precision", "98.32%")
    col3.metric("Spam Recall", "91.41%")

    st.caption(
        "Evaluation results from the original held-out test dataset."
    )

    st.markdown("### 🚀 Key Features")

    features = [
        "Individual SMS classification",
        "Explainable predictions using TF-IDF feature contributions",
        "Structural and metadata message forensics",
        "CSV-based bulk SMS screening",
        "Model performance comparison",
        "SMS corpus exploration and visualisation"
    ]

    for feature in features:
        st.markdown(f"- {feature}")

    st.divider()

    st.markdown("### ⚠️ Limitations")

    st.write("""
    - Predictions are not guarantees that a message is safe or malicious.
    - Legitimate messages may occasionally be classified as spam.
    - New scam patterns may not be represented in the training dataset.
    - Structural indicators provide supporting context, not independent proof of fraud.
    """)

    st.info(
        "This project is an educational machine learning demonstration "
        "and should not replace professional security or fraud detection systems."
    )

    st.markdown("### 👨‍💻 Project Information")

    st.write("**Project:** SMS Threat Intelligence Suite")
    st.write("**Domain:** Machine Learning and Natural Language Processing")
    st.write("**Model:** Linear Support Vector Machine")
    st.write("**Dataset:** UCI SMS Spam Collection")
    


# Footer

st.markdown(
    '<div class="footer">'
    'SMS Threat Intelligence Suite | Built with Python, NLP & Machine Learning'
    '</div>',
    unsafe_allow_html=True
)
