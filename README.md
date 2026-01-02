Project Overview

This project demonstrates the design, training, and deployment of a machine learning model for medical classification using a RESTful API. The system predicts whether a breast tumor is Malignant or Benign based on diagnostic features.

The objective of this assignment was to:

Build an intelligent system using machine learning

Deploy the model as a secure and accessible API

Demonstrate understanding of model monitoring and performance degradation in production

Dataset

Name: Breast Cancer Wisconsin (Diagnostic) Dataset

Source: Scikit-learn built-in datasets

Description:
The dataset contains 569 samples with 30 numerical features derived from digitized images of fine needle aspirate (FNA) of breast masses.

Target Classes:

0 → Malignant

1 → Benign

This dataset was chosen because it is well-structured, widely used for benchmarking, and suitable for demonstrating medical classification tasks.

Model Development
Data Preprocessing

The dataset was split into training and testing sets.

Features were standardized to ensure consistent scale.

No missing values were present in the dataset.

Model Selection

A Logistic Regression classifier was used.

This model was selected because it:

Is interpretable

Performs well on linearly separable data

Produces probability estimates useful for confidence scoring

Model Performance

The trained model achieved the following results on the test set:

Accuracy: ~97%

Precision & Recall: High for both classes

Confidence Scores: Derived from predicted probabilities

The trained model was serialized using joblib and saved for deployment.

API Deployment

The model was deployed using Flask as a REST API.

Available Endpoints
1. Health Check

GET /health

Used to verify that the API is running.

Response:

{
  "status": "API is running"
}

2. Prediction Endpoint

POST /predict

Accepts a JSON payload containing 30 numerical features.

Request Example:

{
  "features": [17.99, 10.38, 122.8, 1001, 0.1184, ...]
}


Response Example:

{
  "prediction": "Malignant",
  "confidence": 0.97
}


The confidence score represents the model’s certainty in its prediction.

Model Monitoring & Performance Degradation

In a real-world production environment, model performance can degrade over time due to:

Data drift: Changes in the distribution of incoming data

Concept drift: Changes in the relationship between features and outcomes

To monitor and mitigate this, the following strategies would be applied:

Logging incoming requests and prediction outputs

Tracking feature statistics (mean, variance, range) and comparing them to training data

Monitoring prediction confidence trends and class distribution

Periodic evaluation on newly labeled data

Triggering retraining when performance metrics fall below acceptable thresholds

Security Considerations

From a security perspective, the system includes:

Input validation to prevent malformed or malicious requests

Logging for anomaly detection and audit purposes

Separation of model training and inference environments

These measures help reduce the risk of adversarial inputs and unauthorized misuse of the system.

Project Structure
project/
│
├── model/
│   └── cancer_model.pkl
│
├── train.py
├── app.py
├── requirements.txt
└── README.md

Conclusion

This project demonstrates an end-to-end intelligent system, from model development to secure API deployment. It highlights practical machine learning implementation, system reliability considerations, and an awareness of security and monitoring challenges in production environments.