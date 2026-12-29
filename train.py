import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,classification_report,confusion_matrix,precision_recall_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

df=pd.read_csv("creditcard.csv").drop_duplicates()
X,y=df.drop(columns="Class"),df["Class"]
print(f"Rows:{len(df)},fraud:{y.sum()},({y.mean():.3%})")


X_train,X_temp,y_train,y_temp=train_test_split(X,y,test_size=0.4,stratify=y,random_state=42)
x_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=0.5,stratify=y_temp,random_state=42)


models={
  "logistic":make_pipeline(StandardScaler(),
                           LogisticRegression(class_weight="balanced",max_iter=1000)),
  "xgboost":XGBClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,scale_pos_weight=(y_train==0).sum()/ y_train.sum(),
                          eval_metric="aucpr",random_state=42),
}


scores={}
for name,model in models.items():
  model.fit(X_train,y_train)
  scores[name]=average_precision_score(y_val,model.predict_proba(x_val)[:,1])
  print(f"{name}: validation PR-AUC={scores[name]:.3f}")

best_name=max(scores,key=scores.get)
best=models[best_name]

precision,recall,cutoffs,=precision_recall_curve(y_val,best.predict_proba(x_val)[:,1])
f1=2*precision*recall/(precision+recall+1e-12)
cutoff=float(cutoffs[np.argmax(f1[:-1])])


prob=best.predict_proba(X_test)[:,1]
pred=(prob>=cutoff).astype(int)
print(f"\nBest model:{best_name},cutoff:{cutoff:.3f}")
print(f"Test PR-AUC:{average_precision_score(y_test,prob):.3f}")
print(confusion_matrix(y_test,pred))
print(classification_report(y_test,pred,digits=3))


joblib.dump({"model":best,"cutoff":cutoff,"columns":list(X.columns)},"fraud_model.joblib")
print("saved fraud_model.joblib")
