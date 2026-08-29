import streamlit as st
import fitz
import pickle
import numpy as np


from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# LOAD MODEL & PREPROCESSING
# ==========================================

@st.cache_resource
def load_model_and_preprocessing():

    model = load_model("models/finalresumeanalyzer.h5")

    with open("models/f1resume_processing.pkl", "rb") as f:
        preprocessing = pickle.load(f)

    return model, preprocessing


model, preprocessing = load_model_and_preprocessing()

tokenizer = preprocessing["tokenizer"]
label_encoder = preprocessing["label_encoder"]
max_length = preprocessing["max_length"]


# ==========================================
# PDF TEXT EXTRACTION
# ==========================================

def extract_text_from_pdf(uploaded_file):

    pdf_bytes = uploaded_file.read()

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    text = ""

    for page in doc:
        text += page.get_text()

    return text


# ==========================================
# CLEAN TEXT
# ==========================================

def clean_text(text):

    import re

    text = str(text)

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    text = text.lower().strip()

    return text


# ==========================================
# PREDICTION
# ==========================================

def predict_resume(resume_text):

    cleaned_text = clean_text(resume_text)

    sequence = tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    padded = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    predicted_index = np.argmax(prediction)

    category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = prediction[predicted_index] * 100

    return category, confidence, prediction


# ==========================================
# HEADER
# ==========================================

st.title("📄 AI Resume Analyzer")

st.markdown(
    "### Analyze your resume using an LSTM-based NLP model"
)

st.write(
    "Upload your resume PDF and get the predicted job category with confidence."
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙️ Model Information")

    st.write("**Model:** Bidirectional LSTM")

    st.write("**Framework:** TensorFlow / Keras")

    st.write("**NLP:** Tokenization + Padding")

    st.write(
        f"**Maximum Sequence Length:** {max_length}"
    )

    st.write(
        f"**Number of Categories:** {len(label_encoder.classes_)}"
    )

    st.divider()

    st.subheader("📌 Categories")

    for category in label_encoder.classes_:

        st.write(f"• {category}")


# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your Resume",
    type=["pdf"]
)


# ==========================================
# ANALYZE
# ==========================================

if uploaded_file is not None:

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    if st.button(
        "🔍 Analyze Resume",
        use_container_width=True
    ):

        with st.spinner(
            "Analyzing your resume..."
        ):

            resume_text = extract_text_from_pdf(
                uploaded_file
            )

            if not resume_text.strip():

                st.error(
                    "❌ Could not extract text from this PDF."
                )

            else:

                category, confidence, prediction = predict_resume(
                    resume_text
                )

                st.divider()

                # ==================================
                # MAIN RESULT
                # ==================================

                st.subheader("🎯 Resume Analysis Result")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Category",
                        category
                    )

                with col2:

                    st.metric(
                        "Confidence",
                        f"{confidence:.2f}%"
                    )


                # ==================================
                # CONFIDENCE PROGRESS
                # ==================================

                st.write("### 📊 Prediction Confidence")

                st.progress(
                    min(int(confidence), 100)
                )


                # ==================================
                # ALL CATEGORY PROBABILITIES
                # ==================================

                st.write(
                    "### 📈 Category-wise Confidence"
                )

                probabilities = {}

                for i, label in enumerate(
                    label_encoder.classes_
                ):

                    probabilities[label] = (
                        prediction[i] * 100
                    )

                sorted_probabilities = sorted(
                    probabilities.items(),
                    key=lambda x: x[1],
                    reverse=True
                )

                for label, probability in sorted_probabilities:

                    col1, col2 = st.columns(
                        [3, 1]
                    )

                    with col1:

                        st.write(label)

                        st.progress(
                            min(
                                int(probability),
                                100
                            )
                        )

                    with col2:

                        st.write(
                            f"**{probability:.2f}%**"
                        )


                # ==================================
                # EXTRACTED TEXT
                # ==================================

                with st.expander(
                    "📄 View Extracted Resume Text"
                ):

                    st.text_area(
                        "Resume Text",
                        resume_text,
                        height=300
                    )