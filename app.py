from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load trained model
model = joblib.load('loan_approval_model.pkl')

app = Flask(__name__)

# Home route
@app.route('/')
def home():
    return '<h2>Loan Approval Prediction API</h2>'

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()  # ✅ fixed

    # Convert input to numpy array
    features = np.array([[
        data['no_of_dependents'],
        data['education'],
        data['self_employed'],
        data['income_annum'],
        data['loan_amount'],
        data['loan_term'],
        data['cibill_score'],
        data['residential_assets_value'],   # ✅ fixed spelling
        data['commercial_assets_value'],
        data['luxury_assets_value'],
        data['bank_assets_value'],
    ]])

    # Model prediction
    prediction = model.predict(features)
    probability = model.predict_proba(features)

    # Result mapping
    result = 'Loan Approved' if prediction[0] == 1 else 'Loan Not Approved'

    # Confidence score
    confidence = np.max(probability) * 100

    return jsonify({
        'prediction': result,
        'confidence': f"{confidence:.2f}%"
    })

# Run server
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

    
    
           
