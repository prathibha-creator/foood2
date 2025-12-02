
import streamlit as st
import pickle
import json
import pandas as pd
import numpy as np

# --- 1. Load Model and Features ---
@st.cache_resource # Cache the model loading for efficiency across reruns
def load_model():
    try:
        with open('rf_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("Error: 'rf_model.pkl' not found. Please ensure the model file is in the same directory.")
        st.stop()

@st.cache_resource # Cache feature loading
def load_features():
    try:
        with open('features_columns.json', 'r') as file:
            features = json.load(file)
        return features
    except FileNotFoundError:
        st.error("Error: 'features_columns.json' not found. Please ensure the feature columns file is in the same directory.")
        st.stop()

model = load_model()
feature_columns = load_features()

# --- 2. Streamlit App Layout and Input Widgets ---
st.set_page_config(layout="wide")
st.title("Customer Churn Prediction App")
st.markdown("Enter customer details below to predict their churn status.")

# Define possible values for categorical features based on the original `X` DataFrame
categorical_options_map = {
    'gender': ['Female', 'Male', 'Other'],
    'city': ['Peshawar', 'Multan', 'Lahore', 'Islamabad', 'Karachi', 'Rawalpindi'],
    'restaurant_name': ["McDonald's", 'KFC', 'Pizza Hut', 'Subway', 'Burger King'],
    'dish_name': ['Burger', 'Fries', 'Pizza', 'Sandwich', 'Pasta', 'Biryani'],
    'category': ['Italian', 'Dessert', 'Fast Food', 'Chinese', 'Breakfast'],
    'payment_method': ['Cash', 'Wallet', 'Card'],
    'delivery_status': ['Cancelled', 'Delayed', 'Delivered']
}

input_data = {}

st.subheader("Customer Information:")

# Create columns for better layout
col1, col2, col3 = st.columns(3)

# Iterate through the feature columns to create inputs
for i, feature in enumerate(feature_columns):
    if i % 3 == 0:
        current_col = col1
    elif i % 3 == 1:
        current_col = col2
    else:
        current_col = col3

    with current_col:
        if feature in categorical_options_map:
            input_data[feature] = st.selectbox(f"**{feature.replace('_', ' ').title()}**", categorical_options_map[feature])
        elif feature == 'age':
            input_data[feature] = st.number_input(f"**{feature.replace('_', ' ').title()}**", min_value=0, max_value=100, value=25, step=1)
        elif feature == 'quantity':
            input_data[feature] = st.number_input(f"**{feature.replace('_', ' ').title()}**", min_value=1, max_value=10, value=1, step=1)
        elif feature == 'price':
            input_data[feature] = st.number_input(f"**{feature.replace('_', ' ').title()}**", min_value=0.0, max_value=2000.0, value=500.0, format="%.2f")
        elif feature == 'order_frequency':
            input_data[feature] = st.number_input(f"**{feature.replace('_', ' ').title()}**", min_value=1, max_value=50, value=20, step=1)
        elif feature == 'loyalty_points':
            input_data[feature] = st.number_input(f"**{feature.replace('_', ' ').title()}**", min_value=0, max_value=500, value=100, step=1)
        elif feature == 'rating':
            input_data[feature] = st.number_input(f"**{feature.replace('_', ' ').title()}**", min_value=1, max_value=5, value=3, step=1)


# --- 3. Create DataFrame from inputs ---
input_df = pd.DataFrame([input_data])

# --- 4. Prediction button ---
st.markdown("
---
") # Separator
if st.button("**Predict Churn**", type="primary"):
    # Make prediction
    prediction = model.predict(input_df)[0]
    # Get probability of the positive class (churned=1)
    prediction_proba = model.predict_proba(input_df)[:, 1][0]

    churn_status = "Inactive (Churned)" if prediction == 1 else "Active (Not Churned)"
    probability_text = f"Probability of Inactive (Churned): **{prediction_proba:.2f}**"

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error(f"The customer is predicted to be: **{churn_status}**")
        st.write(probability_text)
        st.write("❌ This customer is at high risk of churning. Consider targeted retention strategies.")
    else:
        st.success(f"The customer is predicted to be: **{churn_status}**")
        st.write(probability_text)
        st.write("✅ This customer is likely to remain active.")

st.markdown("
---
") # Separator
st.markdown("Developed by Your Name/Team")
    