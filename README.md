# Anomaly-Based Intrusion Detection System

An anomaly-based network intrusion detection system that uses unsupervised machine learning to identify potentially malicious network activity in UNSW-NB15 network traffic data.

The application provides a FastAPI backend for model training and prediction, and a browser-based frontend for submitting network connection features and viewing detection results.

## Features

- Isolation Forest anomaly detection
- One-Class SVM anomaly detection
- UNSW-NB15 training and testing dataset support
- Feature preprocessing with saved encoders and scaler
- REST API for predictions and model metrics
- Browser interface for interactive network traffic analysis
- Prediction logging and model artifacts

## Project Structure

```text
Anomaly_IDS/
├── backend/
│   ├── main.py
│   ├── model_trainer.py
│   ├── utils.py
│   ├── logger.py
│   ├── requirements.txt
│   ├── logs/
│   │   └── predictions.csv
│   └── models/
│       ├── isolation_forest.pkl
│       ├── one_class_svm.pkl
│       ├── scaler.pkl
│       ├── encoders.pkl
│       ├── feature_names.json
│       └── metrics.json
├── frontend/
│   └── index.html
├── data/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
├── ML_Report_AI_Report.pdf
├── ML_Report_Similarity_report.pdf
└── README.md
```

## Technologies

- Python
- FastAPI
- Uvicorn
- Pandas
- NumPy
- scikit-learn
- HTML and JavaScript

## Installation

Python 3.9 or newer is recommended.

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Application

Start the backend API from the project root:

```powershell
cd backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open `frontend/index.html` in a browser. If it does not connect to the API, make sure the backend is running at `http://127.0.0.1:8000`.

## API

### API Documentation

Interactive Swagger documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Common Endpoints

- `POST /predict` - Analyze network traffic features and return anomaly predictions.
- `GET /metrics` - Retrieve saved model evaluation metrics.

Available endpoint names may vary based on the current backend implementation.

## Model Training

The training module prepares the UNSW-NB15 datasets, processes categorical and numerical features, trains Isolation Forest and One-Class SVM models, and saves the trained artifacts for inference.

Run the trainer from the project root or the backend directory:

```powershell
cd backend
python model_trainer.py
```

The generated model and preprocessing files are stored in `backend/models/`.

## Dataset

This project uses the UNSW-NB15 network intrusion dataset:

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

The dataset files should remain in the `data/` directory. Keep the original column names and values when modifying or replacing the training data.

## Prediction Logs

Prediction requests and detection outcomes are recorded in:

```text
backend/logs/predictions.csv
```

## Reports

Project report documents are included in the repository:

- `ML_Report_AI_Report.pdf`
- `ML_Report_Similarity_report.pdf`
