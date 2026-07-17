"""
Customer Churn Prediction System - Flask Backend
A minimalistic web application for predicting customer churn.
Based on the trained RandomForestClassifier model from app.ipynb
"""

from flask import Flask, render_template, request
import pandas as pd
import pickle

# Initialize Flask application
app = Flask(__name__)

# Load the trained model and encoders (from app.ipynb)
MODEL_PATH = 'customer_churn_model.pkl'
ENCODERS_PATH = 'encoders.pkl'

# Global variables to store loaded model and encoders
loaded_model = None
loaded_features = None
encoders = None

def load_model_and_encoders():
    """Load the trained model and label encoders from pickle files"""
    global loaded_model, loaded_features, encoders
    
    if loaded_model is None:
        # Load the model
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
            loaded_model = model_data["model"]
            loaded_features = model_data["features"]
        
        # Load the encoders
        with open(ENCODERS_PATH, 'rb') as f:
            encoders = pickle.load(f)
    
    return loaded_model, loaded_features, encoders

def predict_churn(input_data_dict):
    """
    Predict churn using the trained RandomForestClassifier model.
    Based on the prediction logic from app.ipynb (Cell 74).
    
    Args:
        input_data_dict: Dictionary with all required features
        
    Returns:
        tuple: (prediction, risk_level, churn_probability)
        - prediction: 'Churn' or 'No Churn'
        - risk_level: 'high' or 'low'
        - churn_probability: float between 0 and 1
    """
    # Load model and encoders if not already loaded
    model, features, enc = load_model_and_encoders()
    
    # Create DataFrame from input data
    input_data_df = pd.DataFrame([input_data_dict])
    
    # Encode categorical features using the saved encoders
    for col, le in enc.items():
        if col in input_data_df.columns:
            input_data_df[col] = le.transform(input_data_df[col])
    
    # Ensure columns are in the correct order
    input_data_df = input_data_df[features]
    
    # Make prediction
    prediction = model.predict(input_data_df)[0]
    probability = model.predict_proba(input_data_df)[0]
    
    # Extract churn probability (class 1)
    churn_probability = probability[1]
    
    # Determine prediction and risk level
    if prediction == 1:
        prediction_text = 'Churn'
        risk_level = 'high'
    else:
        prediction_text = 'No Churn'
        risk_level = 'low'
    
    return prediction_text, risk_level, round(churn_probability, 3)


@app.route('/')
def index():
    """Homepage route - displays the input form"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction route - handles form submission and returns prediction result"""
    
    # Extract form data - all features required by the model
    try:
        input_data = {
            'gender': request.form.get('gender', 'Female'),
            'SeniorCitizen': int(request.form.get('senior_citizen', 0)),
            'Partner': request.form.get('partner', 'No'),
            'Dependents': request.form.get('dependents', 'No'),
            'tenure': int(request.form.get('tenure', 0)),
            'PhoneService': request.form.get('phone_service', 'No'),
            'MultipleLines': request.form.get('multiple_lines', 'No'),
            'InternetService': request.form.get('internet_service', 'No'),
            'OnlineSecurity': request.form.get('online_security', 'No'),
            'OnlineBackup': request.form.get('online_backup', 'No'),
            'DeviceProtection': request.form.get('device_protection', 'No'),
            'TechSupport': request.form.get('tech_support', 'No'),
            'StreamingTV': request.form.get('streaming_tv', 'No'),
            'StreamingMovies': request.form.get('streaming_movies', 'No'),
            'Contract': request.form.get('contract_type', 'Month-to-month'),
            'PaperlessBilling': request.form.get('paperless_billing', 'No'),
            'PaymentMethod': request.form.get('payment_method', 'Electronic check'),
            'MonthlyCharges': float(request.form.get('monthly_charges', 0)),
            'TotalCharges': float(request.form.get('total_charges', 0))
        }
        
        # Validate required fields
        if input_data['tenure'] < 0 or input_data['MonthlyCharges'] < 0 or input_data['TotalCharges'] < 0:
            raise ValueError("Negative values not allowed")
            
    except (ValueError, TypeError) as e:
        # Handle invalid input
        return render_template('result.html', 
                             prediction='Error',
                             risk_level='error',
                             probability=0.0,
                             message='Invalid input. Please check your values and try again.')
    
    # Get prediction using the trained model
    prediction, risk_level, churn_probability = predict_churn(input_data)
    
    # Prepare result data with formatted values
    result_data = {
        'prediction': prediction,
        'risk_level': risk_level,
        'probability': churn_probability,
        'tenure': input_data['tenure'],
        'monthly_charges': f"{input_data['MonthlyCharges']:.2f}",
        'total_charges': f"{input_data['TotalCharges']:.2f}",
        'contract_type': input_data['Contract'],
        'payment_method': input_data['PaymentMethod']
    }
    
    return render_template('result.html', **result_data)


if __name__ == '__main__':
    # Run the Flask application
    app.run(debug=True, host='0.0.0.0', port=5000)
