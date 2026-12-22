# Week 4 – AI Project Deployment & Capstone
## Customer Churn Prediction Web Application

This project demonstrates an end-to-end machine learning workflow using a synthetic customer dataset, a Random Forest classifier, Joblib model serialization and a Flask web application.

### Features
- Data preprocessing with a scikit-learn pipeline.
- Random Forest classification.
- Accuracy, precision, recall, F1-score and confusion matrix evaluation.
- Save/load the full model pipeline using Joblib.
- Web form prediction at `/`.
- JSON prediction API at `/api/predict`.
- Health endpoint at `/health`.

### Run locally
```bash
pip install -r requirements.txt
python train_model.py
python app.py
```
Open http://127.0.0.1:5000.

### API example
POST JSON to `/api/predict`:
```json
{
  "account_age_months": 18,
  "monthly_usage_hours": 25,
  "support_calls": 4,
  "monthly_spend": 65,
  "login_frequency": 8,
  "service_rating": 3,
  "plan_type": "Standard"
}
```

The included 650-row dataset is synthetic and for educational use only. Run `python train_model.py` to create the trained model and `outputs/model_evaluation.json`. Do not use this demonstration for real customer decisions.
