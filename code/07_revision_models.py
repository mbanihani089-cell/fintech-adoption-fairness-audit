"""Revision: segmentation robustness (LCA, no-channel k-means), weighting, nested-tuned prospecting and full models, FE logit AMEs, SHAP.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
import pandas as pd, numpy as np
md = pd.read_csv('analysis/model_data_2024.csv')
g = md.groupby('economy').agg(n=('wgt','size'), wsum=('wgt','sum'))
print("sum of weights / n per economy: min %.3f median %.3f max %.3f" % ((g.wsum/g.n).min(), (g.wsum/g.n).median(), (g.wsum/g.n).max()))
raw = pd.read_csv('findex/findex_analysis_sample.csv', usecols=['year','economy','pop_adult','con21','con22'], low_memory=False)
r24 = raw[raw.year==2024]
pop = r24.groupby('economy').pop_adult.first()
sh = (pop.reindex(g.index)/pop.reindex(g.index).sum()*100).sort_values(ascending=False)
print("population share of largest economies in sample (%):", sh.head(5).round(1).to_dict())
print("sample share of same economies (%):", (g.n/g.n.sum()*100).reindex(sh.head(5).index).round(1).to_dict())
c21=pd.to_numeric(r24.con21,errors='coerce'); c22=pd.to_numeric(r24.con22,errors='coerce')
print("con22 asked:", c22.notna().sum(), "| of which con21==1:", ((c21==1)&c22.notna()).sum(), "| con22 asked with con21==0:", ((c21==0)&c22.notna()).sum())
# population-weighted vs sample-weighted merchant pay rate
md['pw'] = md.wgt * md.economy.map(pop/g.wsum)
print("merchant pay: country-sample weighted %.1f%% | population weighted %.1f%%" % (100*np.average(md.merchantpay_dig,weights=md.wgt), 100*np.average(md.merchantpay_dig,weights=md.pw)))


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, lightgbm as lgb, itertools, json, warnings
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
warnings.filterwarnings('ignore')
W=ROOT
md = pd.read_csv('analysis/model_data_2024.csv').merge(pd.read_csv('analysis/segment_assignments_2024.csv')[['wpid_random','segment']], on='wpid_random')
raw = pd.read_csv('findex/findex_analysis_sample.csv', usecols=['year','wpid_random','pop_adult'], low_memory=False)
md = md.merge(raw[raw.year==2024][['wpid_random','pop_adult']], on='wpid_random', how='left')
md['pw'] = md.wgt * md.pop_adult / md.groupby('economycode').wgt.transform('sum')
demo = ['female','age','educ','inc_q','in_workforce','rural']
access_pre = ['acct_fin','acct_mobile','has_phone','smartphone','internet_7d']
behav = ['debit_card','saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account']
country = ['log_gdppc_ppp','gdp_growth','inflation','internet_users_pct','mobile_subs_per100','private_credit_gdp','bank_branches_per100k','atms_per100k','urban_pop_pct','female_lfp','wgi_regulatory_quality','wgi_rule_of_law','wgi_gov_effectiveness','wgi_control_corruption']
FS = {'full': demo+access_pre+behav+country, 'prospect': demo+access_pre+country}
grid = [dict(num_leaves=nl, n_estimators=ne, learning_rate=0.05, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)
        for nl,ne in itertools.product([15,31,63],[200,500])]
y = md.merchantpay_dig.astype(int).values; w = md.wgt.values; g = md.economycode.values
outer = list(GroupKFold(5).split(md, y, g))
chosen = {}
for name, feats in FS.items():
    X = md[feats]; oof = np.zeros(len(md)); oofl = np.zeros(len(md)); chosen[name]=[]
    for k,(tr,te) in enumerate(outer):
        best=(-1,None)
        for p in grid:
            sc=[]
            for itr,iva in GroupKFold(3).split(tr, y[tr], g[tr]):
                a,b = tr[itr], tr[iva]
                m = lgb.LGBMClassifier(**p).fit(X.iloc[a], y[a], sample_weight=w[a])
                sc.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:,1], sample_weight=w[b]))
            if np.mean(sc)>best[0]: best=(np.mean(sc),p)
        chosen[name].append({k2:best[1][k2] for k2 in ['num_leaves','n_estimators']})
        m = lgb.LGBMClassifier(**best[1]).fit(X.iloc[tr], y[tr], sample_weight=w[tr]); oof[te]=m.predict_proba(X.iloc[te])[:,1]
        lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=3000)).fit(X.iloc[tr], y[tr], logisticregression__sample_weight=w[tr])
        oofl[te]=lr.predict_proba(X.iloc[te])[:,1]
    md[f'p_{name}']=oof; md[f'pl_{name}']=oofl
    print(name, "chosen per fold:", chosen[name])
rows=[]
for name in FS:
    for mdl,col in [('LightGBM',f'p_{name}'),('Logistic regression',f'pl_{name}')]:
        p=md[col].values
        fa=[roc_auc_score(y[te],p[te],sample_weight=w[te]) for _,te in outer]
        rows.append(dict(model_set=name, model=mdl, features=len(FS[name]), AUC=roc_auc_score(y,p,sample_weight=w), AUC_fold_sd=np.std(fa,ddof=1),
            PR_AUC=average_precision_score(y,p,sample_weight=w), Brier=brier_score_loss(y,p,sample_weight=w), LogLoss=log_loss(y,p,sample_weight=w),
            AUC_popweighted=roc_auc_score(y,p,sample_weight=md.pw.values)))
perf=pd.DataFrame(rows); print(perf.round(4).to_string(index=False))
os.makedirs('analysis_v2', exist_ok=True)
perf.to_csv('analysis_v2/model_performance.csv', index=False)
json.dump({'grid':[{k:v for k,v in p.items()} for p in grid],'chosen':chosen}, open('analysis_v2/hyperparameters.json','w'), indent=1)
md.to_csv(W+'/.cache/md_v2.csv', index=False)
# final models on all data with most-chosen params
for name,feats in FS.items():
    cp = pd.DataFrame(chosen[name]).mode().iloc[0].to_dict()
    p = {**grid[0], **{k:int(v) for k,v in cp.items()}}
    lgb.LGBMClassifier(**p).fit(md[feats], y, sample_weight=w).booster_.save_model(W+f'/.cache/lgbm_{name}.txt')
    print(name, "final params", cp)


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, statsmodels.api as sm, warnings
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
warnings.filterwarnings('ignore')
md = pd.read_csv('analysis/model_data_2024.csv').merge(pd.read_csv('analysis/segment_assignments_2024.csv')[['wpid_random','segment']], on='wpid_random')
raw = pd.read_csv('findex/findex_analysis_sample.csv', usecols=['year','wpid_random','pop_adult'], low_memory=False)
md = md.merge(raw[raw.year==2024][['wpid_random','pop_adult']], on='wpid_random', how='left')
md['pw'] = md.wgt * md.pop_adult / md.groupby('economycode').wgt.transform('sum')
seg15 = ['acct_fin','acct_mobile','debit_card','saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account','has_phone','smartphone','internet_7d']
noch = ['acct_fin','acct_mobile','debit_card','saved','borrowed','has_phone','smartphone','internet_7d','wage_cash','agri_cash']
segorder=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
w=md.wgt.values
# 1. k-means without payment channels (digital wage/transfer/utility/remittance removed)
X2=md[noch].values; km=KMeans(5,n_init=20,random_state=0).fit(X2,sample_weight=w); md['seg_noch']=km.labels_
# 2. latent class analysis (Bernoulli mixture, EM, survey weights) on the 15 indicators
def lca(X,w,K,seed,iters=300):
    rng=np.random.default_rng(seed); n,d=X.shape; pi=np.full(K,1/K); th=rng.uniform(.2,.8,(K,d)); ll_old=-np.inf
    for _ in range(iters):
        lp=np.log(pi)+X@np.log(th).T+(1-X)@np.log(1-th).T; m=lp.max(1,keepdims=True); r=np.exp(lp-m); s=r.sum(1,keepdims=True); r/=s
        ll=np.sum(w*(m[:,0]+np.log(s[:,0])))
        rw=r*w[:,None]; pi=rw.sum(0)/rw.sum(); th=np.clip((rw.T@X)/rw.sum(0)[:,None],1e-4,1-1e-4)
        if ll-ll_old<1e-6*abs(ll): break
        ll_old=ll
    return r.argmax(1), ll, pi, th
X=md[seg15].values.astype(float)
best=max((lca(X,w,5,s) for s in range(5)), key=lambda t:t[1]); md['seg_lca']=best[0]
nparam=5-1+5*15; bic=-2*best[1]+nparam*np.log(len(X))
# label each alternative cluster by the main segment it overlaps most
def mapping(col):
    ct=pd.crosstab(md[col],md.segment, values=md.wgt, aggfunc='sum').fillna(0); return ct.idxmax(1)
rows=[]
for col,lab in [('seg_noch','k-means without payment channels (10 indicators)'),('seg_lca','Latent class analysis (15 indicators)')]:
    mp=mapping(col); md[col+'_name']=md[col].map(mp)
    agree=np.average(md[col+'_name']==md.segment, weights=w)
    rows.append(dict(method=lab, ARI_vs_main=adjusted_rand_score(md.segment,md[col]), weighted_agreement=agree, distinct_segments_recovered=md[col+'_name'].nunique()))
rob=pd.DataFrame(rows); print(rob.round(3).to_string(index=False)); print("LCA BIC (k=5):", round(bic))
for col in ['seg_noch_name','seg_lca_name']:
    print(col, (md.groupby(col).wgt.sum()/md.wgt.sum()*100).reindex(segorder).round(1).to_dict())
os.makedirs('analysis_v2',exist_ok=True); rob.to_csv('analysis_v2/segment_robustness.csv',index=False)
# 3. population-weighted segment shares and profiles
prof=lambda wc: md.groupby('segment').apply(lambda gg: pd.Series({'share':gg[wc].sum()/md[wc].sum()*100, 'merchant':np.average(gg.merchantpay_dig,weights=gg[wc])*100,'female':np.average(gg.female,weights=gg[wc])*100,'poor40':np.average(gg.poor40,weights=gg[wc])*100,'rural':np.average(gg.rural,weights=gg[wc])*100})).reindex(segorder)
pp=pd.concat({'Economies weighted equally':prof('wgt'),'Population-weighted':prof('pw')},axis=1).round(1); print(pp.to_string()); pp.to_csv('analysis_v2/segment_shares_weighting.csv')
# 4. FE logit: probability weights (var_weights), country-clustered SE, average marginal effects
regs=['female','age','educ2','educ3','inc2','inc3','inc4','inc5','in_workforce','rural','acct_fin','acct_mobile','debit_card','has_phone','smartphone','internet_7d','saved','borrowed','wage_digital','utility_digital','remit_account']
d=md.copy()
for k in (2,3): d[f'educ{k}']=(d.educ==k).astype(float)
for k in (2,3,4,5): d[f'inc{k}']=(d.inc_q==k).astype(float)
fe=pd.get_dummies(d.economycode,prefix='c',drop_first=True,dtype=float)
Xl=sm.add_constant(pd.concat([d[regs].astype(float),fe],axis=1)); yy=d.merchantpay_dig.astype(float)
vw=d.wgt/d.wgt.mean()
res=sm.GLM(yy,Xl,family=sm.families.Binomial(),var_weights=vw).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(d.economycode)[0]})
# AME by finite difference (binary: 0->1; age: +1 year), weighted
b=res.params; V=res.cov_params()
def pred(Xm,bb): return 1/(1+np.exp(-(Xm.values@bb.values)))
ame={}; ame_se={}
for v in regs:
    X1=Xl.copy(); X0=Xl.copy()
    if v=='age': X1[v]=X1[v]+1
    else: X1[v]=1.0; X0[v]=0.0
    # dummy groups: set siblings to 0 when switching educ/inc
    for grp in [['educ2','educ3'],['inc2','inc3','inc4','inc5']]:
        if v in grp:
            for s in grp:
                if s!=v: X1[s]=0.0; X0[s]=0.0
    f=lambda bb: np.average(pred(X1,bb)-pred(X0,bb),weights=vw)
    ame[v]=f(b)
    # delta method via numerical gradient on the variable's own and constant coefficients (full gradient)
    eps=1e-4; grad=np.zeros(len(b))
    for j in range(len(b)):
        bp=b.copy(); bp.iloc[j]+=eps; grad[j]=(f(bp)-ame[v])/eps
    ame_se[v]=np.sqrt(grad@V.values@grad)
out=pd.DataFrame({'coef':b[regs],'se':res.bse[regs],'p':res.pvalues[regs],'odds_ratio':np.exp(b[regs]),'AME':pd.Series(ame),'AME_se':pd.Series(ame_se)})
print(out.round(4).to_string()); out.to_csv('analysis_v2/fe_logit_ame.csv')
print("N",len(d),"economies",d.economycode.nunique())


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, json, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
W=ROOT
md = pd.read_csv(W+'/.cache/md_v2.csv')
md['older50']=(md.age>=50).astype(int); md['low_educ']=(md.educ==1).astype(int)
groups={'Women':'female','Poorest 40%':'poor40','Rural':'rural','Aged 50+':'older50','Primary education or less':'low_educ'}
y=md.merchantpay_dig.astype(int).values; g=md.economycode.values
outer=list(GroupKFold(5).split(md,y,g))
def wq(x,w,q):
    o=np.argsort(x); x,w=x[o],w[o]; c=np.cumsum(w)/w.sum(); return x[min(np.searchsorted(c,q),len(x)-1)]
def metrics(sel, d, wc):
    w=d[wc].values; yy=d.merchantpay_dig.values; out={}
    for name,c in groups.items():
        a=(d[c]==1).values; b=~a
        sr=lambda m: np.average(sel[m],weights=w[m])
        out[name]=dict(sel_dis=sr(a),sel_adv=sr(b),sel_ratio=sr(a)/sr(b),TPR_diff=sr(a&(yy==1))-sr(b&(yy==1)),FPR_diff=sr(a&(yy==0))-sr(b&(yy==0)))
    pos=sel==1
    out['_overall']=dict(precision=np.average(yy[pos],weights=w[pos]),accuracy=np.average(sel==yy,weights=w),TPR=np.average(sel[yy==1],weights=w[yy==1]),selection=np.average(sel,weights=w))
    return out
def rule(d,pcol,wc,share=0.30):
    thr=wq(d[pcol].values,d[wc].values,1-share); return (d[pcol].values>=thr).astype(int)
ctys=md.economycode.unique(); idx={c:np.where(g==c)[0] for c in ctys}; rng=np.random.default_rng(7)
BOOT=[np.concatenate([idx[c] for c in rng.choice(ctys,len(ctys),replace=True)]) for _ in range(200)]
def with_ci(fun, label):
    base=fun(md); rows=[]
    boots=[fun(md.iloc[ii].reset_index(drop=True)) for ii in BOOT]
    for gname in groups:
        r=dict(analysis=label, group=gname, **base[gname])
        for m in ['sel_ratio','TPR_diff']:
            v=[b[gname][m] for b in boots]; r[m+'_lo'],r[m+'_hi']=np.percentile(v,[2.5,97.5])
        rows.append(r)
    ov=base['_overall']; 
    for r in rows: r.update({'precision':ov['precision'],'accuracy':ov['accuracy'],'overall_TPR':ov['TPR'],'overall_selection':ov['selection']})
    return rows
# unaware prospecting model (drop gender, age, education, income, rural)
hp=json.load(open('analysis_v2/hyperparameters.json')); base_p=hp['grid'][0]
cp=pd.DataFrame(hp['chosen']['prospect']).mode().iloc[0].to_dict(); P={**base_p,**{k:int(v) for k,v in cp.items()}}
country=['log_gdppc_ppp','gdp_growth','inflation','internet_users_pct','mobile_subs_per100','private_credit_gdp','bank_branches_per100k','atms_per100k','urban_pop_pct','female_lfp','wgi_regulatory_quality','wgi_rule_of_law','wgi_gov_effectiveness','wgi_control_corruption']
unaware=['in_workforce','acct_fin','acct_mobile','has_phone','smartphone','internet_7d']+country
oof=np.zeros(len(md))
for tr,te in outer:
    m=lgb.LGBMClassifier(**P).fit(md[unaware].iloc[tr],y[tr],sample_weight=md.wgt.values[tr]); oof[te]=m.predict_proba(md[unaware].iloc[te])[:,1]
md['p_unaware']=oof; auc_un=roc_auc_score(y,oof,sample_weight=md.wgt)
print("AUC prospect-unaware:", round(auc_un,4))
# held-out equal-opportunity thresholds: fitted on training-country predictions, applied to held-out countries
fold_of=np.zeros(len(md),int)
for k,(tr,te) in enumerate(outer): fold_of[te]=k
def heldout_sel(d,pcol,attr,wc,share=0.30):
    sel=np.zeros(len(d),int); fo=d['_fold'].values
    for k in range(5):
        trm=fo!=k; tem=fo==k; dt=d[trm]
        thr=wq(dt[pcol].values,dt[wc].values,1-share); tgt=np.average((dt[pcol].values>=thr)[dt.merchantpay_dig.values==1],weights=dt[wc].values[dt.merchantpay_dig.values==1])
        for v in (0,1):
            pm=(dt[attr].values==v)&(dt.merchantpay_dig.values==1)
            t=wq(dt[pcol].values[pm],dt[wc].values[pm],1-tgt)
            m=tem&(d[attr].values==v); sel[m]=(d[pcol].values[m]>=t)
    return sel
md['_fold']=fold_of
rows=[]
for wc,wl in [('wgt','economies equal'),('pw','population')]:
    for pcol,ml in [('p_prospect','Prospecting model'),('p_full','Full model')]:
        rows+=with_ci(lambda d,pcol=pcol,wc=wc: metrics(rule(d,pcol,wc),d,wc), f'{ml} | {wl}')
rows+=with_ci(lambda d: metrics(rule(d,'p_unaware','wgt'),d,'wgt'), 'Prospecting model without sensitive attributes | economies equal')
fa=pd.DataFrame(rows)
mit=[]
for pcol,ml in [('p_prospect','Prospecting model'),('p_full','Full model')]:
    for gname,attr in groups.items():
        f=lambda d,attr=attr,pcol=pcol: metrics(heldout_sel(d,pcol,attr,'wgt'),d,'wgt')
        base=f(md); boots=[f(md.iloc[ii].reset_index(drop=True)) for ii in BOOT[:100]]
        r=dict(analysis=f'{ml} | held-out equal-opportunity thresholds', group=gname, **base[gname], **{k:v for k,v in base['_overall'].items()})
        for m in ['sel_ratio','TPR_diff','precision']:
            v=[(b[gname][m] if m in b[gname] else b['_overall'][m]) for b in boots]; r[m+'_lo'],r[m+'_hi']=np.percentile(v,[2.5,97.5])
        mit.append(r)
mit=pd.DataFrame(mit)
fa.to_csv('analysis_v2/fairness_audit.csv',index=False); mit.to_csv('analysis_v2/fairness_mitigation_heldout.csv',index=False)
pd.set_option('display.width',250)
print(fa[['analysis','group','sel_ratio','sel_ratio_lo','sel_ratio_hi','TPR_diff','TPR_diff_lo','TPR_diff_hi','precision']].round(3).to_string(index=False))
print(mit[['analysis','group','sel_ratio','sel_ratio_lo','sel_ratio_hi','TPR_diff','TPR_diff_lo','TPR_diff_hi','precision','precision_lo','precision_hi','accuracy']].round(3).to_string(index=False))
# targeting-share sweep
sw=[]
for pcol,ml in [('p_prospect','Prospecting model'),('p_full','Full model')]:
    for s in [0.1,0.2,0.3,0.4,0.5]:
        mm=metrics(rule(md,pcol,'wgt',s),md,'wgt')
        for gname in groups: sw.append(dict(model=ml,share=s,group=gname,sel_ratio=mm[gname]['sel_ratio'],TPR_diff=mm[gname]['TPR_diff'],precision=mm['_overall']['precision']))
sw=pd.DataFrame(sw); sw.to_csv('analysis_v2/targeting_sweep.csv',index=False)
print(sw.pivot_table(index=['model','group'],columns='share',values='sel_ratio').round(2).to_string())
print(sw.pivot_table(index=['model','group'],columns='share',values='TPR_diff').mul(100).round(1).to_string())
pd.DataFrame({'model':['Prospecting without sensitive attributes'],'AUC':[auc_un]}).to_csv('analysis_v2/auc_unaware.csv',index=False)
md.to_csv(W+'/.cache/md_v2b.csv',index=False)


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, lightgbm as lgb, shap
W=ROOT
md=pd.read_csv(W+'/.cache/md_v2.csv')
demo=['female','age','educ','inc_q','in_workforce','rural']; acc=['acct_fin','acct_mobile','has_phone','smartphone','internet_7d']
behav=['debit_card','saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account']
country=['log_gdppc_ppp','gdp_growth','inflation','internet_users_pct','mobile_subs_per100','private_credit_gdp','bank_branches_per100k','atms_per100k','urban_pop_pct','female_lfp','wgi_regulatory_quality','wgi_rule_of_law','wgi_gov_effectiveness','wgi_control_corruption']
FS={'prospect':demo+acc+country,'full':demo+acc+behav+country}
grp={**{f:'Demographic' for f in demo},**{f:'Access' for f in acc},**{f:'Behaviour' for f in behav},**{f:'Country' for f in country}}
samp=md.sample(15000, random_state=3); w=samp.wgt.values
segorder=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
wm=lambda df: pd.Series(np.average(df.values,axis=0,weights=w[:len(df)] if len(df)==len(w) else None),index=df.columns)
for name,feats in FS.items():
    b=lgb.Booster(model_file=W+f'/.cache/lgbm_{name}.txt'); sv=shap.TreeExplainer(b).shap_values(samp[feats]); sv=sv[1] if isinstance(sv,list) else sv
    S=pd.DataFrame(sv,columns=feats,index=samp.index)
    glob=pd.Series(np.average(S.abs().values,axis=0,weights=w),index=feats).sort_values(ascending=False)
    gt=pd.DataFrame({'feature':glob.index,'group':[grp[f] for f in glob.index],'mean_abs_shap':glob.values,'share_pct':100*glob.values/glob.sum(),
                     'direction_corr':[np.corrcoef(samp[f].fillna(samp[f].median()),S[f])[0,1] for f in glob.index]})
    gt.to_csv(f'analysis_v2/shap_global_{name}.csv',index=False)
    print(name, "group shares:", gt.groupby('group').share_pct.sum().round(1).to_dict()); print(gt.head(12).round(3).to_string(index=False))
    seg=pd.DataFrame({s: np.average(S[samp.segment==s].abs().values,axis=0,weights=w[(samp.segment==s).values]) for s in segorder},index=feats).loc[glob.index[:12]]
    seg.to_csv(f'analysis_v2/shap_by_segment_{name}.csv'); print(seg.round(3).to_string())
    sg={f:{int(k):round(np.average(S[f][samp[f]==k],weights=w[(samp[f]==k).values]),3) for k in sorted(samp[f].dropna().unique())} for f in ['female','rural','inc_q','educ']}
    print("signed demographic SHAP:", sg)
    S.to_csv(W+f'/.cache/shap_{name}.csv')
print("segment counts in sample:", samp.segment.value_counts().to_dict())
