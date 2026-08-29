# 📄 Resume Analyzer using LSTM

A machine learning-based **Resume Analyzer** that analyzes resume text extracted from PDF files and predicts the relevant **job category** using an LSTM (Long Short-Term Memory) neural network.

The application provides a simple web interface using **Streamlit**, where users can upload a resume in PDF format and get the predicted job category.

##  Features

* Upload resume in PDF format
* Extract text from the uploaded PDF
* Preprocess and clean resume text
* Convert text into sequences using Tokenization
* Use a trained LSTM model for prediction
* Display the predicted resume/job category
* Simple and interactive Streamlit interface

##  Technologies Used

* Python
* TensorFlow / Keras
* LSTM
* NLP
* NumPy
* Pandas
* Scikit-learn
* Streamlit
* PyPDF2
* Pickle

##  Project Workflow

```text
Resume PDF
    ↓
PDF Text Extraction
    ↓
Text Preprocessing
    ↓
Tokenization
    ↓
Padding
    ↓
LSTM Model
    ↓
Prediction
    ↓
Job Category
```

## 📁 Project Structure

```text
Resume-Analyzer/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
│
├── models/
│   └── resumeanalyzer.keras
│
├── preprocessing/
│   └── resume_processing.pkl
│
└── dataset/
    └── resume_dataset.csv
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Resume-Analyzer
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

Upload a resume PDF and the system will extract the resume text and predict its job category.

##  Model

The project uses an **LSTM-based neural network** for text classification.

The basic pipeline is:

```text
Text → Tokenization → Padding → Embedding → LSTM → Dense → Prediction
```

The trained model and preprocessing/tokenizer objects are saved so that they can be reused during prediction without retraining the model.

##  Example

**Input:**

```text
Resume containing Python, Machine Learning,
Pandas, NumPy, TensorFlow and Data Science skills.
```

**Output:**

```text
Predicted Category: Data Science
```

##  Limitations

* Prediction quality depends heavily on the quality and size of the training dataset.
* Resumes with very little relevant information may produce inaccurate predictions.
* Different resume formats and PDF extraction quality can affect the result.
* The model should not be considered a replacement for professional recruitment decisions.

##  Future Improvements

* Improve dataset size and quality
* Add more job categories
* Improve PDF text extraction
* Experiment with Bidirectional LSTM
* Compare LSTM with Transformer-based models
* Add resume skill extraction
* Add resume-job matching score
* Deploy the application online

##  Author

**Sourav Sharma**

MCA | AI/ML & Python Enthusiast
