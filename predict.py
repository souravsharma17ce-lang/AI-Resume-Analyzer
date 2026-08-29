import re 
import pickle
import numpy as np


from pypdf import PdfReader
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


#load model
model = load_model("models/finalresumeanalyzer.h5")


# Load preprocessing
with open("models/f1resume_processing.pkl", "rb") as f:
    preprocessing = pickle.load(f)

tokenizer = preprocessing["tokenizer"]
label_encoder = preprocessing["label_encoder"]
max_length = preprocessing["max_length"]




#text cleaniing
def clean_text(text):

    text = str(text)

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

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


#pdf text
def extract_text_from_pdf(pdf_file):

    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + " "

    return text




def predict_resume(resume_text):

    # Cleaning
    cleaned_text = clean_text(resume_text)

    # Text → Tokens
    sequence = tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    # Padding
    padded = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    # Prediction
    prediction = model.predict(
        padded,
        verbose=0
    )

    print("Prediction probabilities:")
    print(prediction[0])

    print("Sum:", np.sum(prediction[0]))


    #highest probaiity
    predicted_id = np.argmax(prediction[0])

    #confi
    confidence = prediction[0][predicted_id]




    # Number → Category
    predicted_category = label_encoder.inverse_transform(
        [predicted_id]
    )[0]

    return predicted_category, confidence


#test 
if __name__ == "__main__":


    resume_text = """
Human Resources professional with experience in recruitment, employee relations, talent acquisition, onboarding, and performance management. Skilled in managing the complete recruitment lifecycle, including sourcing candidates, screening resumes, conducting interviews, coordinating with hiring managers, and maintaining employee records.

Experienced in handling HR policies, employee engagement activities, attendance management, payroll coordination, and resolving employee concerns. Strong communication and interpersonal skills with the ability to work effectively with employees and management.

Skills:
Recruitment, Talent Acquisition, Employee Relations, HR Operations, Performance Management, Employee Engagement, Onboarding,
"""

    category, confidence = predict_resume(
        resume_text
    )

    print("Category:", category)
    print(
        "Confidence:",
        round(confidence * 100, 2),
        "%"
    )





    
    

