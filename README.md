# 🌧️ Rainfall Prediction — Mumbai, India

A machine learning model to forecast rainfall patterns in Mumbai, India, built to support water allocation decisions and reservoir management.

## 🔍 Problem Statement
Mumbai experiences extreme rainfall variability — from dangerous floods to severe droughts. Accurate rainfall forecasting helps city planners and water authorities allocate resources efficiently and prepare for extreme weather events.

## 🛠️ Tech Stack
- **Python** — Pandas, NumPy, Scikit-learn
- **Visualization** — Matplotlib, Seaborn
- **Deployment** — Streamlit

## 📊 Models Used
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost

## ⚙️ Features Used
- Historical rainfall data
- Seasonal and monthly patterns
- Temperature and humidity indicators

## 🚀 How to Run
```bash
pip install -r requirements.txt
# Train the model first
python train_and_save_model.py
# Then launch the app
streamlit run app.py
```

## 📁 Project Structure
```
├── Spinnaker Analytics - Project 1.ipynb   # EDA and model building
├── train_and_save_model.py                 # Model training script
├── app.py                                  # Streamlit web app
```

## 📌 Key Insights
- Monsoon months (June–September) account for over 90% of annual rainfall
- Seasonal lag features significantly improved model accuracy
- Random Forest outperformed linear models for this time-series-like problem

---
*Project completed as part of Data Science internship at Spinnaker Analytics LLC (2024–2025)*

