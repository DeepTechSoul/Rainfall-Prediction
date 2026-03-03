import streamlit as st
import pickle
import numpy as np

# Load the pre-trained XGBoost model
with open('xgboost_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Title of the app
st.title('Monthly Rainfall Prediction with XGBoost')

# Input fields for year and month
year = st.number_input('Year', value=2024, min_value=1900, max_value=2100)
month = st.selectbox('Month', options=[
    'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'
])

# Convert month name to numerical value
month_mapping = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,
    'May': 5, 'Jun': 6, 'Jul': 7, 'Aug': 8,
    'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}
month_num = month_mapping[month]

# Button to make prediction
if st.button('Predict'):
    # Prepare input for the model
    features = np.array([[year, month_num]])
    
    # Predict
    prediction = model.predict(features)
    
    # Display the result
    st.write(f"Predicted Total Rainfall: {prediction[0]:.2f} mm")
