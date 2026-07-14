from flask import Flask, request, jsonify
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and feature columns
model = joblib.load('random_forest_regressor_model.joblib')
model_features = joblib.load('model_features.joblib')

def preprocess_input(data):
    # Convert input data to DataFrame
    df_input = pd.DataFrame([data])

    # Ensure 'Unit_Price' (if present) is handled correctly for consistency, though not needed for prediction input
    # if 'Unit_Price' in df_input.columns:
    #     df_input['Unit_Price'] = df_input['Unit_Price'].astype(str).str.replace('[^0-9.]', '', regex=True).astype(float)

    # Identify categorical columns from the original training data that are also in the input
    # This assumes that the input data structure will be similar to the original df before one-hot encoding
    original_categorical_cols = [
        'Catagory',
        'Supplier_Name',
        'Warehouse_Location',
        'Status',
    ] # Add other categorical columns if any from df.columns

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

@app.route('/predict', methods=['POST'])
def predict():
    try:
        json_ = request.json
        # Example of expected input JSON:
        # {
        #     "Stock_Quantity": 50,
        #     "Reorder_Level": 20,
        #     "Reorder_Quantity": 30,
        #     "Sales_Volume": 100,
        #     "Inventory_Turnover_Rate": 60,
        #     "Catagory": "Beverages",
        #     "Supplier_Name": "Feedmix",
        #     "Warehouse_Location": "36 3rd Place",
        #     "Status": "Active"
        # }

        processed_data = preprocess_input(json_)
        prediction = model.predict(processed_data)[0]

        return jsonify({'prediction': float(prediction)})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # For production, consider using a more robust WSGI server like Gunicorn
    app.run(debug=True, host='0.0.0.0', port=5000)
