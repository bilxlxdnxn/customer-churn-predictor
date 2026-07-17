# Customer Churn Predictor

A web application that predicts whether a telecom customer is likely to churn, built on a trained Random Forest model and the IBM Telco Customer Churn dataset.

Users fill out a form with customer attributes (demographics, services, billing), and the app returns a churn/no-churn prediction with a probability score.

## Screenshots

<table>
  <tr>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/73149c9d-bb29-493a-9928-a44785517bbb" width="100%" height="400" style="object-fit: cover; object-position: top;" />
    </td>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/bca9be29-8855-4609-9256-e92c319601c8" width="100%" height="400" style="object-fit: cover; object-position: top;" />
    </td>
  </tr>
  <tr>
    <td align="center"><sub>Input form</sub></td>
    <td align="center"><sub>Prediction result</sub></td>
  </tr>
</table>

## Tech Stack

- **Backend**: Python, Flask
- **ML Model**: Trained and compared RandomForestClassifier, XGBoost, and DecisionTreeClassifier using cross-validation; best-performing model (RandomForestClassifier) saved as a pickle file
- **Frontend**: HTML, Tailwind CSS (CDN), Jinja2 templating
- **Dataset**: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (included as CSV for reference/retraining)

## Project Structure

```
├── app.py                         # Flask application and prediction logic
├── app.ipynb                      # Jupyter notebook (data exploration, model training)
├── customer_churn_model.pkl       # Trained RandomForestClassifier and feature list
├── encoders.pkl                   # Fitted LabelEncoders for categorical features
├── telco_customer_churn.csv       # Source dataset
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

Three models — RandomForestClassifier, XGBoost, and DecisionTreeClassifier — were trained and evaluated in `app.ipynb` using cross-validation. The best-performing model was selected and saved to `customer_churn_model.pkl` along with its expected feature order. Categorical features are encoded with `LabelEncoder` instances saved separately in `encoders.pkl`.

To retrain the model, run the notebook `app.ipynb`. The optional dependencies needed for retraining (matplotlib, seaborn, imbalanced-learn, xgboost, jupyter) are listed as comments in `requirements.txt`.

To retrain the model, run the notebook `app.ipynb`. The optional dependencies needed for retraining (matplotlib, seaborn, imbalanced-learn, xgboost, jupyter) are listed as comments in `requirements.txt`.

## Configuration

The app runs on `0.0.0.0:5000` with debug mode enabled by default (suitable for local development). To change this, edit the `app.run()` call at the bottom of `app.py`.

No environment variables or external configuration files are required.
