"""Revision: regional, MENA and predicted-adoption results.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
import pandas as pd, numpy as np, os, json
W=ROOT; A='analysis/'; V='analysis_v2/'
md=pd.read_csv(W+'/.cache/md_v2b.csv')
def wq(x,w,q):
    o=np.argsort(x); x,w=x[o],w[o]; c=np.cumsum(w)/w.sum(); return x[min(np.searchsorted(c,q),len(x)-1)]
thr=wq(md.p_prospect.values,md.wgt.values,0.70); md['sel']=(md.p_prospect>=thr).astype(int)
segorder=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
# predicted but not yet adopting
md['pna']=((md.sel==1)&(md.merchantpay_dig==0)).astype(int); non=md[md.merchantpay_dig==0]
ut=pd.DataFrame({'nonpayers_selected':non.groupby('segment').apply(lambda g: np.average(g.pna,weights=g.wgt)*100),
                 'share_of_all':md[md.pna==1].groupby('segment').wgt.sum()/md[md.pna==1].wgt.sum()*100}).reindex(segorder)
ov_pna=np.average(non.pna,weights=non.wgt)*100; print("predicted-not-adopting share of non-payers:",round(ov_pna,1)); print(ut.round(1))
def gap(g,c):
    a=g[g[c]==1]; b=g[g[c]==0]
    return np.nan if len(a)<50 or len(b)<50 else 100*(np.average(a.sel,weights=a.wgt)-np.average(b.sel,weights=b.wgt))
reg=md.groupby('regionwb').apply(lambda g: pd.Series({'economies':g.economycode.nunique(),'merchant':np.average(g.merchantpay_dig,weights=g.wgt)*100,**{s:np.average(g.segment==s,weights=g.wgt)*100 for s in segorder},'gw':gap(g,'female'),'gp':gap(g,'poor40'),'gr':gap(g,'rural')}))
ct=md.groupby(['regionwb','economy']).apply(lambda g: pd.Series({'n':len(g),'merchant':np.average(g.merchantpay_dig,weights=g.wgt)*100,**{s:np.average(g.segment==s,weights=g.wgt)*100 for s in segorder},'gw':gap(g,'female'),'gp':gap(g,'poor40'),'gr':gap(g,'rural')})).reset_index()
ct.to_csv(V+'country_heterogeneity.csv',index=False); reg.to_csv(V+'region_summary.csv')
print(reg.round(1).to_string()); print("women gap range",ct.gw.min().round(1),ct.gw.max().round(1),"n<-5:",(ct.gw<-5).sum())
me=ct[ct.regionwb.str.startswith('Middle East')]; print(me[['economy','merchant','Connected but unbanked','gw','gp','gr']].round(1).to_string(index=False))
ut.to_csv(V+'predicted_not_adopting.csv')
me.to_csv(V+'mena_economies.csv',index=False)
