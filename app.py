from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import logging
import os

app = Flask(__name__)

# Initialize logging
logging.basicConfig(level=logging.INFO)

# Load the trained model or retrain it if the model is not found
MODEL_FILE = 'heart_disease_model.pkl'
if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
else:
    logging.error("Model not found! Retrain or load a valid model.")
    model = None  # Placeholder if you want to handle retraining or return an error


@app.route('/')
def home():
    """Render the homepage with an input form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle predictions based on user input."""
    try:
        # Extract form data
        data = request.form.to_dict()
        logging.info(f"Received input data: {data}")

        # Validate that all fields are present
        expected_fields = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                           'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        if not all(field in data for field in expected_fields):
            return jsonify({'error': 'All fields must be provided'}), 400

        # Convert the data into the appropriate format for the model
        input_data = {k: float(v) for k, v in data.items()}
        features = pd.DataFrame([input_data])

        # Make a prediction
        prediction = model.predict(features)[0]
        result = 'No heart disease' if prediction == 0 else 'Heart disease'

        # Log the result
        logging.info(f"Prediction result: {result}")

        return render_template('index.html', prediction=result)

    except Exception as e:
        logging.error(f"Error occurred during prediction: {str(e)}")
        return jsonify({'error': 'An error occurred', 'details': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check route."""
    return jsonify({"status": "OK"}), 200


if __name__ == '__main__':
    app.run(debug=True)
