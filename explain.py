import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

saved=joblib.load("fraud_model.joblib")
model,cutoff=saved["model"],saved["cutoff"]

df=pd.read_csv("creditcard.csv").drop_duplicates()
X,y=df.drop(columns="Class"),df["Class"]
_,X_temp,_,y_temp=train_test_split(X,y,test_size=0.4,stratify=y,random_state=42)
_,X_test,_,_=train_test_split(X_temp,y_temp,test_size=0.5,stratify=y_temp,random_state=42)

prob=model.predict_proba(X_test)[:,1]
flagged=X_test[prob>=cutoff]
sample=X_test.sample(min(2000,len(X_test)),random_state=42)
sample=pd.concat([sample,flagged]).drop_duplicates()

explainer=shap.TreeExplainer(model)

shap.summary_plot(explainer.shap_values(sample),sample,show=False)
plt.tight_layout()
plt.savefig("shap_summary.png",dpi=150)
plt.close()

top=X_test.iloc[[prob.argmax()]]
shap.plots.waterfall(explainer(top)[0],show=False)
plt.tight_layout()
plt.savefig("shap_one_payment.png",dpi=150,bbox_inches="tight")
plt.close()


print(f"Flagged payments:{len(flagged)}")
print("Saved shap_summary.png and shap_one_payment.png")
