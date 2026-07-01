# 🍷 Wine Quality Prediction using Artificial Neural Networks (ANN)

## 📌 Project Overview

The **Wine Quality Prediction** project is a Deep Learning-based classification system that predicts the quality of red wine using its physicochemical properties. The model is built using an **Artificial Neural Network (ANN)** and deployed through an interactive **Streamlit** web application, allowing users to input wine characteristics and receive instant quality predictions.

The project demonstrates the complete machine learning workflow, including data preprocessing, feature engineering, handling class imbalance, model training, hyperparameter optimization, performance evaluation, and deployment.


## 🎯 Objectives

* Predict wine quality based on physicochemical features.
* Develop an accurate Artificial Neural Network (ANN) classifier.
* Handle imbalanced data using SMOTE.
* Optimize model performance using Optuna.
* Deploy the trained model as a user-friendly Streamlit web application.

  
## 📂 Dataset

The project uses the **Red Wine Quality Dataset**, which contains physicochemical measurements of red wine samples.

### Input Features

* Fixed Acidity
* Volatile Acidity
* Citric Acid
* Residual Sugar
* Chlorides
* Free Sulfur Dioxide
* Total Sulfur Dioxide
* Density
* pH
* Sulphates
* Alcohol

### Target Variable

* Wine Quality (Quality Score)

## 🛠 Technologies Used

* Python
* TensorFlow / Keras
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Optuna
* SMOTE (Imbalanced-learn)
* Joblib
* Streamlit


## 📊 Project Workflow

### 1. Data Collection

* Loaded the Wine Quality dataset.
* Explored dataset structure and feature distributions.

### 2. Data Preprocessing

* Checked for missing values and duplicates.
* Performed feature scaling using **StandardScaler**.
* Encoded target labels for multiclass classification.

### 3. Handling Class Imbalance

* Applied **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the training dataset.

### 4. Model Development

* Designed an Artificial Neural Network using TensorFlow/Keras.
* Configured hidden layers, activation functions, dropout, and optimizer.

### 5. Hyperparameter Optimization

* Used **Optuna** to tune:

  * Number of hidden layers
  * Number of neurons
  * Learning rate
  * Batch size
  * Dropout rate
  * Optimizer

### 6. Model Evaluation

* Measured model performance using:

  * Accuracy
  * Precision
  * Recall
  * F1-Score
  * Confusion Matrix

### 7. Model Deployment

* Saved the trained model and preprocessing objects.
* Developed an interactive Streamlit application for real-time wine quality prediction.


## ✨ Features

* Interactive Streamlit interface
* Manual input of wine characteristics
* Real-time wine quality prediction
* Quality category display (Low, Medium, High)
* Prediction confidence score
* User-friendly dashboard

## 📁 Project Structure

Wine_Quality_Prediction/
│
├── app.py
├── model.h5
├── scaler.pkl
├── feature_columns.pkl
├── requirements.txt
├── README.md
├── notebook.ipynb
│
└── assets/
    ├── images/
    └── screenshots/
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Wine-Quality-Prediction.git
```

Navigate to the project folder:

```bash
cd Wine-Quality-Prediction
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 📷 Application Features

The Streamlit application enables users to:

* Enter physicochemical properties of wine
* Predict wine quality instantly
* View confidence scores
* Display wine quality categories:

  * 🔴 Low Quality
  * 🟡 Medium Quality
  * 🟢 High Quality


## 📈 Future Improvements

* Support both Red and White Wine datasets.
* Integrate Explainable AI (SHAP/LIME) for prediction interpretation.
* Deploy the application on Streamlit Cloud or Render.
* Add data visualization and analytics dashboard.
* Enable batch prediction through CSV file uploads.

## 🎓 Learning Outcomes

This project provided hands-on experience with:

* Data preprocessing and feature engineering
* Handling imbalanced datasets using SMOTE
* Artificial Neural Networks (ANN)
* Hyperparameter tuning with Optuna
* Model evaluation and performance analysis
* Model serialization using Joblib
* Streamlit application development and deployment
