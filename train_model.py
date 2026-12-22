from pathlib import Path
import json, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"data/customer_churn.csv")
X=df.drop(columns=["churned"]); y=df["churned"]
num=["account_age_months","monthly_usage_hours","support_calls","monthly_spend","login_frequency","service_rating"]
cat=["plan_type"]
prep=ColumnTransformer([
 ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
 ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)
])
model=Pipeline([("prep",prep),("rf",RandomForestClassifier(n_estimators=150,max_depth=10,class_weight="balanced",random_state=42))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model.fit(Xtr,ytr); pred=model.predict(Xte)
metrics={"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred,zero_division=0),"f1_score":f1_score(yte,pred,zero_division=0),"confusion_matrix":confusion_matrix(yte,pred).tolist(),"train_rows":len(Xtr),"test_rows":len(Xte)}
(ROOT/"models").mkdir(exist_ok=True); (ROOT/"outputs").mkdir(exist_ok=True)
joblib.dump(model,ROOT/"models/churn_model.joblib")
(ROOT/"outputs/model_evaluation.json").write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
