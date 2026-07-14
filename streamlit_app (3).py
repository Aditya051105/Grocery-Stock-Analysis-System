import streamlit as st
import pandas as pd
import joblib

st.title('Grocery Unit Price Prediction App')

# Load the trained model and feature columns
model = joblib.load('random_forest_regressor_model.joblib')
model_features = joblib.load('model_features.joblib')

def preprocess_input(input_data):
    # Create a DataFrame from input data
    df_input = pd.DataFrame([input_data])

    # List all categorical columns identified during training, excluding ones dropped during X creation
    # These are the ones that were one-hot encoded
    original_categorical_cols = [
        'Catagory',
        'Supplier_Name',
        'Warehouse_Location',
        'Status',
    ]
    
    # Filter to only include categorical columns present in the input for one-hot encoding
    categorical_cols_to_encode = [col for col in original_categorical_cols if col in df_input.columns]

    # Apply one-hot encoding to categorical features in the input
    df_input_encoded = pd.get_dummies(df_input, columns=categorical_cols_to_encode, drop_first=True)

    # Align columns with the model's training features
    # Add missing columns with 0, and remove extra columns
    for col in model_features:
        if col not in df_input_encoded.columns:
            df_input_encoded[col] = 0
    df_input_final = df_input_encoded[model_features]

    return df_input_final

# Input form for new predictions
st.header('Enter Product Details for Prediction')

# Numerical Inputs
stock_quantity = st.number_input('Stock Quantity', min_value=0, value=50)
reorder_level = st.number_input('Reorder Level', min_value=0, value=20)
reorder_quantity = st.number_input('Reorder Quantity', min_value=0, value=30)
sales_volume = st.number_input('Sales Volume', min_value=0, value=100)
inventory_turnover_rate = st.number_input('Inventory Turnover Rate', min_value=0, value=60)

# Categorical Inputs - these should match the unique values from your training data
# For simplicity, using a few example categories. You might need to adjust these based on your actual data.
catagory = st.selectbox('Category', ['Beverages', 'Grains & Pulses', 'Dairy', 'Fruits & Vegetables', 'Seafood', 'Oils & Fats'])
supplier_name = st.selectbox('Supplier Name', ['Feedmix', 'Jaxnation', 'Vinder', 'Brightbean', 'Topicstorm', 'Shuffledrive', 'Gabcube', 'Lajo', 'Dazzlesphere', 'Yakijo'])
warehouse_location = st.text_input('Warehouse Location', '36 3rd Place') # Can be many, a selectbox might be too long
status = st.selectbox('Status', ['Active', 'Discontinued', 'Backordered'])

if st.button('Predict Unit Price'):
    input_data = {
        'Stock_Quantity': stock_quantity,
        'Reorder_Level': reorder_level,
        'Reorder_Quantity': reorder_quantity,
        'Sales_Volume': sales_volume,
        'Inventory_Turnover_Rate': inventory_turnover_rate,
        'Catagory': catagory,
        'Supplier_Name': supplier_name,
        'Warehouse_Location': warehouse_location,
        'Status': status,
    }

    try:
        processed_input = preprocess_input(input_data)
        prediction = model.predict(processed_input)[0]
        st.success(f'Predicted Unit Price: ${prediction:.2f}')
    except Exception as e:
        st.error(f'Error during prediction: {e}')
