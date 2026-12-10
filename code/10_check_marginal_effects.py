"""Check: AMEs as discrete 0-to-1 changes versus derivatives.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
import pandas as pd, numpy as np, statsmodels.api as sm
d=pd.read_csv('analysis/model_data_2024.csv')
bins=['female','in_workforce','rural','acct_fin','acct_mobile','debit_card','has_phone','smartphone','internet_7d','saved','borrowed','wage_digital','utility_digital','remit_account']
X=pd.concat([d[bins+['age']],pd.get_dummies(d.educ.astype(int),prefix='educ',drop_first=True),pd.get_dummies(d.inc_q.astype(int),prefix='inc',drop_first=True),pd.get_dummies(d.economycode,drop_first=True)],axis=1).astype(float)
X=sm.add_constant(X); m=sm.GLM(d.merchantpay_dig,X,family=sm.families.Binomial(),var_weights=d.wgt).fit()
w=d.wgt.values; p=m.predict(X)
out=[]
for v in ['acct_mobile','debit_card','acct_fin','utility_digital','female','rural','saved']:
    deriv=np.average(m.params[v]*p*(1-p),weights=w)
    X1=X.copy();X1[v]=1;X0=X.copy();X0[v]=0
    disc=np.average(m.predict(X1)-m.predict(X0),weights=w)
    out.append((v,round(100*deriv,2),round(100*disc,2)))
print(pd.DataFrame(out,columns=['variable','derivative (pp)','discrete 0->1 (pp)']).to_string(index=False))
