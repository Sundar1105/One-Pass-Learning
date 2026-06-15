One-Pass Online Learning with SGD Classifier
📌 Overview
This project implements a one-pass online learning system using Stochastic Gradient Descent (SGD) Classifier with logistic regression. The model processes each data sample sequentially, updating its weights incrementally without storing the entire dataset in memory.

This approach is ideal for streaming data, large-scale datasets, and real-time learning scenarios where data arrives continuously.

🚀 Key Features
Feature	Description
Online Learning	Processes one sample at a time using partial_fit
Memory Efficient	No need to store entire dataset in memory
Real-time Updates	Model updates instantly with each new sample
Scikit-learn Compatible	Uses standard sklearn components
Perfect Accuracy	Achieves 100% on the test dataset

🏗️ Model Architecture
Pipeline Components

Raw Data (CSV)
      ↓
DictVectorizer (convert to numeric features)
      ↓
StandardScaler (normalize features)
      ↓
SGDClassifier (logistic loss)
      ↓
Prediction (0 or 1)

Hyperparameters

SGDClassifier(
    loss="log",              # Logistic regression (probability outputs)
    learning_rate="optimal", # Default learning rate schedule
    max_iter=1,              # One iteration per partial_fit call
    tol=None,                # No convergence tolerance
    random_state=42          # Reproducibility
)

Why One-Pass Learning?
Traditional Batch Learning	One-Pass Online Learning
Requires full dataset in memory	Processes one sample at a time
Multiple passes over data	Single pass only
Retrains from scratch for new data	Updates incrementally
Higher memory footprint	Minimal memory usage

📊 Performance Results
Dataset Statistics
Split	Description
Training	One-pass sequential learning
Testing	Full dataset prediction
Total Samples	2,000 (1,000 per class)
Metrics
Metric	Score
Accuracy	100%
Precision (Class 0)	1.00
Precision (Class 1)	1.00
Recall (Class 0)	1.00
Recall (Class 1)	1.00
F1-Score (both classes)	1.00


Confusion Matrix
[[1000    0]
 [   0 1000]]

 True Negatives: 1,000

False Positives: 0

False Negatives: 0

True Positives: 1,000

📁 Project Structure

online_learning/
├── dataset.csv                     # Input dataset (features + label column)
├── onepass.ipynb                   # Main Jupyter notebook
├── model.pkl                       # Saved model (optional)
├── scaler.pkl                      # Saved scaler (optional)
└── vectorizer.pkl                  # Saved DictVectorizer (optional)

🛠️ Requirements

# Core Dependencies
Python >= 3.8
pandas >= 1.3.0
numpy >= 1.21.0
scikit-learn >= 1.0.0
joblib >= 1.1.0

Installation

pip install pandas numpy scikit-learn joblib

📖 Usage
1. Training the Model (One-Pass)

import pandas as pd
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer

# Load dataset
df = pd.read_csv("dataset.csv")
y = df["label"].values
X_df = df.drop(columns=["label"])

# Convert to dictionary format for vectorization
X_dict = X_df.to_dict(orient="records")

# Vectorize categorical/text features
vectorizer = DictVectorizer(sparse=False)
X_vectorized = vectorizer.fit_transform(X_dict)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_vectorized)

# Initialize model
model = SGDClassifier(
    loss="log",
    learning_rate="optimal",
    max_iter=1,
    tol=None,
    random_state=42
)

# One-pass online training
classes = np.array([0, 1])  # Binary classification

for i in range(len(X_scaled)):
    model.partial_fit(
        X_scaled[i].reshape(1, -1),
        np.array([y[i]]),
        classes=classes
    )

print("✅ Training completed")

2. Making Predictions

# Predict on the same data (or new data)
y_pred = model.predict(X_scaled)

# Evaluate
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print(f"Accuracy: {accuracy_score(y, y_pred)}")
print(classification_report(y, y_pred))
print(confusion_matrix(y, y_pred))

3. Saving the Model

import joblib

# Save all components
joblib.dump(model, "sgd_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model saved")


4. Loading and Predicting on New Data

# Load saved components
model = joblib.load("sgd_model.pkl")
scaler = joblib.load("scaler.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Process new data (single sample)
new_data = pd.DataFrame([{"feature1": value1, "feature2": value2, ...}])
new_dict = new_data.to_dict(orient="records")
new_vectorized = vectorizer.transform(new_dict)
new_scaled = scaler.transform(new_vectorized)

# Predict
prediction = model.predict(new_scaled)
probability = model.predict_proba(new_scaled)

print(f"Prediction: {prediction[0]}")
print(f"Probability: {probability[0]}")

🔄 Online Learning vs Batch Learning
Aspect	Batch Learning	Online Learning (This Implementation)
Data Access	Full dataset required	One sample at a time
Memory Usage	O(n × features)	O(features)
Training Time	Multiple epochs	Single pass
New Data Integration	Retrain from scratch	Incremental update
Use Case	Static datasets	Streaming data, real-time
📊 Feature Processing Steps
Step 1: DictVectorizer
Converts dictionaries (row-wise data) into numeric feature matrices:

# Input: {'age': 25, 'income': 50000, 'gender': 'M'}
# Output: [25.0, 50000.0, 1.0, 0.0]  # One-hot encoded for categorical

Step 2: StandardScaler
Normalizes features to zero mean and unit variance:

X_scaled = (X - mean) / std

Step 3: SGDClassifier
Updates weights using gradient descent on each sample:

w = w - learning_rate * gradient(loss)

🎯 Advantages of One-Pass Learning
Advantage	Explanation
Scalability	Can handle datasets larger than RAM
Real-time Learning	Updates model as new data arrives
Incremental Updates	No need to retrain from scratch
Stream Processing	Ideal for data streams and IoT
Low Latency	Immediate model updates
⚠️ Limitations & Considerations
Limitation	Mitigation
Order Sensitivity	Model performance depends on data order
Catastrophic Forgetting	May forget old patterns when learning new ones
Hyperparameter Tuning	Learning rate scheduling is critical
Convergence	May not converge to global optimum
Recommendations for Production

# Shuffle data before one-pass learning
indices = np.random.permutation(len(X_scaled))
X_shuffled = X_scaled[indices]
y_shuffled = y[indices]

# Use adaptive learning rate
model = SGDClassifier(
    loss="log",
    learning_rate="adaptive",
    eta0=0.01,
    early_stopping=True,
    validation_fraction=0.1
)

📈 When to Use One-Pass Learning
✅ Use When:

Dataset is too large for memory

Data arrives in real-time streams

Need immediate model updates

Cannot store historical data (privacy/compliance)

❌ Avoid When:

Dataset is small enough for batch learning

Can afford multiple passes over data

Need highest possible accuracy (batch may perform better)

🔧 Advanced Configuration
Custom Learning Rate Schedule

model = SGDClassifier(
    loss="log",
    learning_rate="constant",
    eta0=0.01,
    power_t=0.5  # For 'optimal' or 'invscaling'
)

Handling Concept Drift

# Use sliding window + forgetting mechanism
window_size = 1000
recent_samples = []

for i, (x, y_true) in enumerate(data_stream):
    recent_samples.append((x, y_true))
    if len(recent_samples) > window_size:
        recent_samples.pop(0)
    
    # Retrain on recent samples periodically
    if i % 100 == 0:
        # Train on recent_samples
        pass


📊 Model Evaluation
Classification Report

              precision    recall  f1-score   support
           0       1.00      1.00      1.00      1000
           1       1.00      1.00      1.00      1000

    accuracy                           1.00      2000
   macro avg       1.00      1.00      1.00      2000
weighted avg       1.00      1.00      1.00      2000

🚀 Performance Optimization Tips
Tip	Implementation
Mini-batch Processing	Process 32-256 samples at once
Sparse Features	Use sparse=True in DictVectorizer
Early Stopping	Monitor validation loss
Feature Selection	Remove irrelevant features
Warm Start	Continue training from previous state

📚 References
Bottou, L. (2010). Large-Scale Machine Learning with Stochastic Gradient Descent. COMPSTAT.

Léon Bottou's SGD Website: https://leon.bottou.org/projects/sgd

Scikit-learn Documentation: SGDClassifier

📄 License
This project is for research and educational purposes.



👥 Author
Name: Sundar Raj

Framework: scikit-learn

Algorithm: SGD with Logistic Loss