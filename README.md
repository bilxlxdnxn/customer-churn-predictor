# Customer Churn Predictor

A web application that predicts whether a telecom customer is likely to churn, built on a trained Random Forest model and the IBM Telco Customer Churn dataset.

Users fill out a form with customer attributes (demographics, services, billing), and the app returns a churn/no-churn prediction with a probability score.

## Tech Stack

- **Backend**: Python, Flask
- **ML Model**: scikit-learn RandomForestClassifier (pre-trained, loaded from pickle)
- **Frontend**: HTML, Tailwind CSS (CDN), Jinja2 templating
- **Dataset**: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (included as CSV for reference/retraining)

## Project Structure

```
├── app.py                         # Flask application and prediction logic
├── app.ipynb                      # Jupyter notebook (data exploration, model training)
├── customer_churn_model.pkl       # Trained RandomForestClassifier and feature list
├── encoders.pkl                   # Fitted LabelEncoders for categorical features
├── telco_customer_churn.csv                   # Source dataset
├── requirements.txt               # Python dependencies
├── templates/
│   ├── base.html                  # Base template (Tailwind config, layout)
│   ├── index.html                 # Input form (19 customer features)
│   └── result.html                # Prediction result display
└── static/                        # Static assets (currently unused)
```

## Setup

Requires Python 3.7+.

```bash
# Clone the repository
git clone <repo-url>
cd churn-predictor

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Open `http://localhost:5000` in a browser. Fill in the customer details form and submit to get a churn prediction.

The result page shows:
- **Prediction**: Churn or No Churn
- **Churn probability**: percentage likelihood
- **Input summary**: the values you submitted

## Features

- Accepts all 19 features used by the trained model (gender, tenure, services, contract type, billing, etc.)
- Returns churn probability alongside the binary prediction
- Color-coded risk display (red for churn, green for no churn)
- Input validation with error handling for invalid or negative values
- Responsive layout

## Model Details

The model is a `RandomForestClassifier` trained in `app.ipynb` on the Telco Customer Churn dataset. Categorical features are encoded with `LabelEncoder` instances saved in `encoders.pkl`. The model and its expected feature order are stored together in `customer_churn_model.pkl`.

To retrain the model, run the notebook `app.ipynb`. The optional dependencies needed for retraining (matplotlib, seaborn, imbalanced-learn, xgboost, jupyter) are listed as comments in `requirements.txt`.

## Configuration

The app runs on `0.0.0.0:5000` with debug mode enabled by default (suitable for local development). To change this, edit the `app.run()` call at the bottom of `app.py`.

No environment variables or external configuration files are required.
