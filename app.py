from pathlib import Path
import joblib, pandas as pd
from flask import Flask, jsonify, render_template, request
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"models/churn_model.joblib"
app=Flask(__name__)
model=joblib.load(MODEL) if MODEL.exists() else None
FIELDS=["account_age_months","monthly_usage_hours","support_calls","monthly_spend","login_frequency","service_rating","plan_type"]

def predict(data):
    missing=[x for x in FIELDS if x not in data]
    if missing: raise ValueError("Missing fields: "+", ".join(missing))
    row={k:data[k] for k in FIELDS}
    frame=pd.DataFrame([row])
    label=int(model.predict(frame)[0])
    probability=float(model.predict_proba(frame)[0][1])
    return {"prediction":label,"label":"Likely to churn" if label else "Likely to stay","churn_probability":round(probability,4)}

@app.get("/")
def home(): return render_template("index.html",result=None,error=None)
@app.post("/predict")
def form_predict():
    if model is None: return render_template("index.html",result=None,error="Run python train_model.py first.")
    try:
        result=predict(request.form); result["percent"]=round(result["churn_probability"]*100,1)
        return render_template("index.html",result=result,error=None)
    except Exception as e: return render_template("index.html",result=None,error=str(e)),400
@app.post("/api/predict")
def api_predict():
    if model is None: return jsonify({"error":"Model not trained"}),503
    try: return jsonify(predict(request.get_json(force=True)))
    except Exception as e: return jsonify({"error":str(e)}),400
@app.get("/health")
def health(): return jsonify({"status":"ok","model_loaded":model is not None})
if __name__=="__main__": app.run(debug=True)
