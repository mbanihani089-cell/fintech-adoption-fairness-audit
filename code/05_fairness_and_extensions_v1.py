"""First-round fairness audit, remedies, barriers, scams, regions, 2021 and any-payment robustness.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os
W=ROOT
md = pd.read_csv(W+'/.cache/md_with_oof.csv')
md['older50'] = (md.age>=50).astype(int); md['low_educ']=(md.educ==1).astype(int)
groups = {'Women':'female','Poorest 40%':'poor40','Rural':'rural','Aged 50+':'older50','Primary education or less':'low_educ'}
def wq(x,w,q):
    o=np.argsort(x); x,w=x[o],w[o]; c=np.cumsum(w)/w.sum(); return x[np.searchsorted(c,q)]
def rates(df, p, thr):
    s=(df[p]>=thr).astype(float); w=df.wgt; y=df.merchantpay_dig
    wm=lambda m: np.average(s[m],weights=w[m]) if m.sum()>0 else np.nan
    return dict(selection=wm(np.ones(len(df),bool)), TPR=wm(y==1), FPR=wm(y==0),
                precision=np.average(y[s==1],weights=w[s==1]) if (s==1).any() else np.nan,
                mean_pred=np.average(df[p],weights=w), observed=np.average(y,weights=w))
def audit(df, p, thr):
    out=[]
    for name,c in groups.items():
        a=rates(df[df[c]==1],p,thr); b=rates(df[df[c]==0],p,thr)
        out.append(dict(group=name, sel_dis=a['selection'], sel_adv=b['selection'], sel_diff=a['selection']-b['selection'], sel_ratio=a['selection']/b['selection'],
                        TPR_dis=a['TPR'], TPR_adv=b['TPR'], TPR_diff=a['TPR']-b['TPR'], FPR_diff=a['FPR']-b['FPR'],
                        prec_dis=a['precision'], prec_adv=b['precision'],
                        calib_dis=a['mean_pred']-a['observed'], calib_adv=b['mean_pred']-b['observed'], base_dis=a['observed'], base_adv=b['observed']))
    return pd.DataFrame(out)
thr = wq(md.p_gbm.values, md.wgt.values, 0.70)
base = audit(md,'p_gbm',thr)
# country-cluster bootstrap
rng=np.random.default_rng(7); ctys=md.economycode.unique(); idx={c:np.where(md.economycode.values==c)[0] for c in ctys}
boots=[]
for b in range(200):
    pick=rng.choice(ctys,len(ctys),replace=True); ii=np.concatenate([idx[c] for c in pick]); d=md.iloc[ii]
    t=wq(d.p_gbm.values,d.wgt.values,0.70); boots.append(audit(d,'p_gbm',t)[['group','sel_diff','sel_ratio','TPR_diff','FPR_diff']])
B=pd.concat(boots)
ci=B.groupby('group').quantile([0.025,0.975]).unstack()
for m in ['sel_diff','sel_ratio','TPR_diff','FPR_diff']:
    base[m+'_lo']=base.group.map(ci[(m,0.025)]); base[m+'_hi']=base.group.map(ci[(m,0.975)])
pd.set_option('display.width',250)
print("threshold (weighted 70th pct of predicted prob):", round(thr,3))
show = base[['group','base_dis','base_adv','sel_dis','sel_adv','sel_ratio','sel_ratio_lo','sel_ratio_hi','TPR_diff','TPR_diff_lo','TPR_diff_hi','FPR_diff','calib_dis','calib_adv']].round(3)
print(show.to_string(index=False))
base.to_csv('analysis/fairness_audit_2024.csv', index=False)
# equal-opportunity post-processing per attribute
overall = rates(md,'p_gbm',thr); tgt=overall['TPR']
mit=[]
for name,c in groups.items():
    d=md.copy(); s=np.zeros(len(d))
    for v in (0,1):
        m=(d[c]==v).values; pos=m&(d.merchantpay_dig==1).values
        t=wq(d.p_gbm.values[pos], d.wgt.values[pos], 1-tgt); s[m]=(d.p_gbm.values[m]>=t)
    d['sel']=s; w=d.wgt; y=d.merchantpay_dig
    r=lambda m: np.average(d.sel[m],weights=w[m])
    mit.append(dict(group=name, TPR_dis=r((d[c]==1)&(y==1)), TPR_adv=r((d[c]==0)&(y==1)),
                    sel_dis=r(d[c]==1), sel_adv=r(d[c]==0), overall_selection=r(np.ones(len(d),bool)),
                    precision=np.average(y[d.sel==1],weights=w[d.sel==1]), accuracy=np.average((d.sel==y),weights=w),
                    base_precision=overall['precision'], base_accuracy=np.average(((md.p_gbm>=thr).astype(int)==md.merchantpay_dig),weights=md.wgt)))
mit=pd.DataFrame(mit); mit['sel_ratio']=mit.sel_dis/mit.sel_adv
print("\nbefore: overall TPR", round(tgt,3), "precision", round(overall['precision'],3))
print(mit.round(3).to_string(index=False))
mit.to_csv('analysis/fairness_mitigation_2024.csv', index=False)


# ---------------------------------------------------------------------
import pandas as pd
dic = pd.read_csv('findex/variable_dictionary.csv')
v = ['account_fin','account_mob','fin2','saved','borrowed','receive_wages','receive_transfers','receive_pension','receive_agriculture','pay_utilities','remittances','mobileowner','internetaccess','merchantpay_dig','anydigpayment','fin11a','fin11b','fin11c','fin11d','fin11e','fin11f','fin11g','fin11h','fin13a','fin13b','fin13c','fin13d','fin14a','fin14b','fin14c','fin14d','fin14e','con21','con22']
pd.set_option('display.max_colwidth',140,'display.width',260)
print(dic[dic.variable.isin(v)][['variable','label','in_2021','in_2024','coding']].to_string(index=False))
d=pd.read_csv('findex/findex_analysis_sample.csv',usecols=['year','economy','receive_wages','pay_utilities','remittances','mobileowner','internetaccess','fin2','saved','merchantpay_dig'],low_memory=False)
d21=d[d.year==2021]
for c in ['receive_wages','pay_utilities','remittances','mobileowner','internetaccess','fin2','saved','merchantpay_dig']:
    print(c, pd.to_numeric(d21[c],errors='coerce').value_counts(dropna=False).sort_index().to_dict())


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, statsmodels.formula.api as smf
W=ROOT
md = pd.read_csv(W+'/.cache/md_with_oof.csv')
raw = pd.read_csv('findex/findex_analysis_sample.csv', low_memory=False)
raw = raw[raw.year==2024][['wpid_random','fin11a','fin11b','fin11c','fin11d','fin11e','fin11f','fin14a','fin14b','fin14c','fin14d','fin14e']]
md = md.merge(raw, on='wpid_random', how='left')
segorder=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
def wmean(x,w): m=x.notna(); return np.average(x[m],weights=w[m])*100 if m.sum()>=30 else np.nan
# 1. barriers
bar_lab={'fin11a':'Too far','fin11b':'Fees too expensive','fin11c':'Lack documentation','fin11d':'Lack money','fin11e':'Family member has one','fin11f':'Lack trust'}
mm_lab={'fin14a':'Too far','fin14b':'Too expensive','fin14c':'Lack documentation','fin14d':'Lack money','fin14e':'Worried about security'}
nb = md[md.account==0]
b1 = pd.DataFrame({s:{bar_lab[c]:wmean(pd.to_numeric(g[c],errors='coerce'),g.wgt) for c in bar_lab} for s,g in nb.groupby('segment')})[[s for s in segorder if s in nb.segment.unique()]]
b1['All unbanked']=[wmean(pd.to_numeric(nb[c],errors='coerce'),nb.wgt) for c in bar_lab]
b1.loc['n (unbanked)']=[ (nb.segment==s).sum() for s in b1.columns[:-1]]+[len(nb)]
print("Reasons for no account (% of unbanked, weighted):\n", b1.round(1).to_string())
nm = md[md.acct_mobile==0]
b2 = pd.DataFrame({s:{mm_lab[c]:wmean(pd.to_numeric(g[c],errors='coerce'),g.wgt) for c in mm_lab} for s,g in nm.groupby('segment')})[segorder]
b2.loc['n answering']=[pd.to_numeric(g['fin14a'],errors='coerce').notna().sum() for s,g in nm.groupby('segment')][:0] or [pd.to_numeric(nm[nm.segment==s]['fin14a'],errors='coerce').notna().sum() for s in segorder]
print("\nReasons for no mobile money account (% of those without, weighted):\n", b2.round(1).to_string())
b1.round(1).to_csv('analysis/barriers_no_account_2024.csv'); b2.round(1).to_csv('analysis/barriers_no_mobile_money_2024.csv')
# 2. scam exposure
sc = pd.DataFrame({s:{'Received scam call/text (%)':wmean(g.con21,g.wgt),'Sent money to a scammer (%)':wmean(g.con22,g.wgt),'n asked scam question':g.con21.notna().sum()} for s,g in md.groupby('segment')})[segorder]
print("\nScam exposure by segment:\n", sc.round(1).to_string())
sc.round(1).to_csv('analysis/scam_exposure_2024.csv')
d=md[md.con21.notna()].copy(); d['seg']=pd.Categorical(d.segment, categories=segorder)
fit=smf.glm('con21 ~ C(seg) + female + age + C(educ) + C(inc_q) + rural + C(economycode)', data=d, family=__import__('statsmodels.api').api.families.Binomial(), freq_weights=d.wgt/d.wgt.mean()).fit(cov_type='cluster', cov_kwds={'groups':pd.factorize(d.economycode)[0]})
sres = pd.DataFrame({'coef':fit.params,'se':fit.bse,'p':fit.pvalues}).filter(like='seg',axis=0)
sres['odds_ratio']=np.exp(sres.coef); print("\nScam-call logit (country FE, clustered SE), ref = Offline and excluded:\n", sres.round(3).to_string())
sres.round(4).to_csv('analysis/scam_logit_2024.csv')
# 3. untapped potential
def wq(x,w,q):
    o=np.argsort(x); x,w=x[o],w[o]; c=np.cumsum(w)/w.sum(); return x[np.searchsorted(c,q)]
thr=wq(md.p_gbm.values, md.wgt.values, 0.70)
md['untapped']=((md.p_gbm>=thr)&(md.merchantpay_dig==0)).astype(int)
non = md[md.merchantpay_dig==0]
ut = pd.DataFrame({'share_of_nonpayers_untapped_pct':non.groupby('segment').apply(lambda g: np.average(g.untapped,weights=g.wgt)*100),
                   'share_of_all_untapped_pct':md[md.untapped==1].groupby('segment').wgt.sum()/md[md.untapped==1].wgt.sum()*100}).loc[segorder]
print("\nUntapped potential (predicted top-30% but not yet paying digitally):\n", ut.round(1).to_string(), "\noverall untapped share of non-payers:", round(np.average(non.untapped,weights=non.wgt)*100,1))
ut.round(2).to_csv('analysis/untapped_potential_2024.csv')
up = md[md.untapped==1]; print("untapped profile (weighted %):", {c: round(np.average(up[c],weights=up.wgt)*100,1) for c in ['female','poor40','rural','smartphone','acct_fin','acct_mobile','debit_card']})
# 4. country heterogeneity
md['sel']=(md.p_gbm>=thr).astype(int)
def gap(g,c):
    a=g[g[c]==1]; b=g[g[c]==0]
    if len(a)<50 or len(b)<50: return np.nan
    return 100*(np.average(a.sel,weights=a.wgt)-np.average(b.sel,weights=b.wgt))
ct = md.groupby(['regionwb','economy']).apply(lambda g: pd.Series({'n':len(g),'merchant_pay_pct':np.average(g.merchantpay_dig,weights=g.wgt)*100,
       **{f'{s}_pct':np.average(g.segment==s,weights=g.wgt)*100 for s in segorder},
       'sel_gap_women_pp':gap(g,'female'),'sel_gap_poor40_pp':gap(g,'poor40'),'sel_gap_rural_pp':gap(g,'rural')})).round(1).reset_index()
ct.to_csv('analysis/country_heterogeneity_2024.csv', index=False)
reg = md.groupby('regionwb').apply(lambda g: pd.Series({'economies':g.economycode.nunique(),'merchant_pay_pct':np.average(g.merchantpay_dig,weights=g.wgt)*100,
       **{s:np.average(g.segment==s,weights=g.wgt)*100 for s in segorder},'gap_women':gap(g,'female'),'gap_poor40':gap(g,'poor40'),'gap_rural':gap(g,'rural')})).round(1)
print("\nBy region:\n", reg.to_string()); reg.to_csv('analysis/region_summary_2024.csv')
mena = ct[ct.regionwb.str.startswith('Middle East')]
print("\nMENA economies:\n", mena.drop(columns='regionwb').to_string(index=False))
print("\nwomen gap range across countries:", ct.sel_gap_women_pp.min(), ct.sel_gap_women_pp.max(), "| economies with women gap < -5pp:", (ct.sel_gap_women_pp<-5).sum())


# ---------------------------------------------------------------------
import lightgbm as lgb, statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
demo = ['female','age','educ','inc_q','in_workforce','rural']
access = ['acct_fin','acct_mobile','debit_card','has_phone','smartphone','internet_7d']
behav = ['saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account']
country = ['log_gdppc_ppp','gdp_growth','inflation','internet_users_pct','mobile_subs_per100','private_credit_gdp','bank_branches_per100k','atms_per100k','urban_pop_pct','female_lfp','wgi_regulatory_quality','wgi_rule_of_law','wgi_gov_effectiveness','wgi_control_corruption']
params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)
def cv(feats, ycol):
    y=md[ycol].astype(int).values; w=md.wgt.values; oof=np.zeros(len(md))
    for tr,te in GroupKFold(5).split(md,y,md.economycode):
        m=lgb.LGBMClassifier(**params).fit(md[feats].iloc[tr],y[tr],sample_weight=w[tr]); oof[te]=m.predict_proba(md[feats].iloc[te])[:,1]
    return oof, roc_auc_score(y,oof,sample_weight=w)
# unawareness: drop sensitive attributes (gender, age, education, income, rural)
unaware = ['in_workforce']+access+behav+country
md['p_unaware'], auc_u = cv(unaware,'merchantpay_dig')
thr_u = wq(md.p_unaware.values, md.wgt.values, 0.70)
ua = audit(md,'p_unaware',thr_u); ua.insert(1,'model','Without sensitive attributes')
b0 = base.copy(); b0.insert(1,'model','Full model')
comp = pd.concat([b0[ua.columns], ua])[['group','model','sel_dis','sel_adv','sel_ratio','TPR_diff','FPR_diff']]
print("AUC full 0.9323 | AUC unaware", round(auc_u,4)); print(comp.round(3).to_string(index=False))
comp.to_csv('analysis/fairness_unawareness_2024.csv', index=False)
# second outcome: any digital payment
feats = demo+access+behav+country
md['p_any'], auc_any = cv(feats,'anydigpayment')
md_any = md.copy(); md_any['merchantpay_dig']=md_any['anydigpayment']   # reuse audit on new outcome
thr_a = wq(md.p_any.values, md.wgt.values, 0.50)  # base rate ~50%: target top 50%
aa = audit(md_any,'p_any',thr_a); aa.insert(1,'outcome','Any digital payment (top 50% targeted)')
print("\nAUC anydigpayment:", round(auc_any,4)); print(aa[['group','sel_dis','sel_adv','sel_ratio','TPR_diff','FPR_diff']].round(3).to_string(index=False))
aa.to_csv('analysis/fairness_audit_anydigpayment_2024.csv', index=False)
pd.DataFrame({'model':['LightGBM, merchant payment','LightGBM without sensitive attributes','LightGBM, any digital payment'],'AUC_country_heldout':[0.9323,auc_u,auc_any]}).round(4).to_csv('analysis/model_auc_variants_2024.csv',index=False)
# FE logit benchmark (econometric)
f = 'merchantpay_dig ~ female + age + I(age**2/100) + C(educ) + C(inc_q) + in_workforce + rural + acct_fin + acct_mobile + debit_card + has_phone + smartphone + internet_7d + saved + borrowed + wage_digital + utility_digital + remit_account + C(economycode)'
lg = smf.glm(f, data=md, family=sm.families.Binomial(), freq_weights=md.wgt/md.wgt.mean()).fit(cov_type='cluster', cov_kwds={'groups':pd.factorize(md.economycode)[0]})
tab = pd.DataFrame({'coef':lg.params,'se':lg.bse,'p':lg.pvalues}); tab=tab[~tab.index.str.startswith('C(economycode)') & (tab.index!='Intercept')]
tab['odds_ratio']=np.exp(tab.coef); print("\nFE logit (country fixed effects, SE clustered by country):\n", tab.round(3).to_string())
tab.round(4).to_csv('analysis/fe_logit_merchantpay_2024.csv')
md[['wpid_random','economycode','segment','p_gbm','p_unaware','p_any']].to_csv(W+'/.cache/preds_2024.csv', index=False)


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, lightgbm as lgb
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, roc_auc_score
from sklearn.model_selection import GroupKFold
W=ROOT
raw = pd.read_csv('findex/findex_analysis_sample.csv', low_memory=False)
num=lambda d,c: pd.to_numeric(d[c],errors='coerce')
def build(d, yr):
    F=pd.DataFrame(index=d.index)
    F['acct_fin']=num(d,'account_fin'); F['acct_mobile']=num(d,'account_mob').fillna(0); F['debit_card']=num(d,'fin2')
    F['saved']=num(d,'saved'); F['borrowed']=num(d,'borrowed')
    rc=lambda c,bad: num(d,c).where(num(d,c)!=bad)
    rw=rc('receive_wages',5); F['wage_digital']=(rw==1).astype(float).where(rw.notna()); F['wage_cash']=rw.isin([2,3]).astype(float).where(rw.notna())
    rt=rc('receive_transfers',5); F['transfer_digital']=(rt==1).astype(float).where(rt.notna())
    ra=rc('receive_agriculture',5); F['agri_cash']=ra.isin([2,3]).astype(float).where(ra.notna())
    pu=rc('pay_utilities',5); F['utility_digital']=(pu==1).astype(float).where(pu.notna()); F['utility_cash']=pu.isin([2,3]).astype(float).where(pu.notna())
    if yr==2021:
        rm=rc('remittances',6); F['remit_account']=(rm==1).astype(float).where(rm.notna()); F['has_phone']=num(d,'mobileowner'); F['internet']=num(d,'internetaccess')
    else:
        rm=rc('domestic_remittances',4); F['remit_account']=(rm==1).astype(float).where(rm.notna()); F['has_phone']=num(d,'con1'); F['internet']=num(d,'con24')
    return F
seg_vars=['acct_fin','acct_mobile','debit_card','saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account','has_phone','internet']
fair=['female','age','educ','inc_q','poor40','in_workforce']
country=['log_gdppc_ppp','gdp_growth','inflation','internet_users_pct','mobile_subs_per100','private_credit_gdp','bank_branches_per100k','atms_per100k','urban_pop_pct','female_lfp','wgi_regulatory_quality','wgi_rule_of_law','wgi_gov_effectiveness','wgi_control_corruption']
out={}
for yr in (2021,2024):
    d=raw[raw.year==yr].copy(); F=build(d,yr)
    for c in seg_vars: d[c]=F[c]
    for c in fair+['rural','merchantpay_dig','anydigpayment']: d[c]=num(d,c)
    need=seg_vars+fair+['merchantpay_dig']
    share_missing=d.groupby('economy')[need].apply(lambda g: g.isna().mean())
    drop_e=share_missing[(share_missing>=0.9).any(axis=1)].index.tolist()
    n0=len(d); d=d[~d.economy.isin(drop_e)]; n1=len(d); d=d.dropna(subset=need)
    print(f"{yr}: dropped economies (question not asked): {drop_e}; rows {n0}->{n1}->{len(d)} after item non-response; economies {d.economycode.nunique()}")
    out[yr]=d
# segmentation, k=5, same variables both waves
names={}
prof_all={}
for yr,d in out.items():
    X=d[seg_vars].values; w=d.wgt.values
    km=KMeans(5,n_init=10,random_state=0).fit(X,sample_weight=w); d['seg']=km.labels_
    labs=[KMeans(5,n_init=10,random_state=s).fit(X,sample_weight=w).labels_ for s in range(1,4)]
    sub=np.random.default_rng(1).choice(len(X),20000,replace=False)
    print(yr,"k=5 silhouette",round(silhouette_score(X[sub],km.labels_[sub],metric='hamming'),3),"stability ARI",round(np.mean([adjusted_rand_score(km.labels_,l) for l in labs]),3))
    P=d.groupby('seg').apply(lambda g: pd.Series({**{c:np.average(g[c],weights=g.wgt)*100 for c in seg_vars+['merchantpay_dig']},'share':g.wgt.sum()/d.wgt.sum()*100}))
    # name by rules
    def nm(r):
        if r.acct_fin>90 and r.acct_mobile>50: return 'Digitally integrated'
        if r.acct_mobile>50: return 'Mobile-money users'
        if r.acct_fin>90: return 'Banked, cash-reliant'
        if r.internet>60: return 'Connected but unbanked'
        return 'Offline and excluded'
    P['name']=P.apply(nm,axis=1); d['segment']=d.seg.map(P.name); prof_all[yr]=P.set_index('name')
segorder=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
cmp=pd.concat({yr:p.groupby(level=0).first()[['share','acct_fin','acct_mobile','debit_card','internet','merchantpay_dig']] for yr,p in prof_all.items()},axis=1).reindex(segorder).round(1)
print("\nSegment profiles, 14 comparable variables (weighted %):\n", cmp.to_string())
cmp.to_csv('analysis/segments_2021_vs_2024_comparable.csv')
# model + fairness, comparable features
params=dict(n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,random_state=42,verbose=-1)
feats=['female','age','educ','inc_q','in_workforce','rural']+seg_vars+country
def wq(x,w,q):
    o=np.argsort(x); x,w=x[o],w[o]; c=np.cumsum(w)/w.sum(); return x[np.searchsorted(c,q)]
groups={'Women':'female','Poorest 40%':'poor40','Rural':'rural','Aged 50+':'older50','Primary education or less':'low_educ'}
rows=[]
for yr,d in out.items():
    d['older50']=(d.age>=50).astype(int); d['low_educ']=(d.educ==1).astype(int)
    y=d.merchantpay_dig.astype(int).values; w=d.wgt.values; oof=np.zeros(len(d))
    for tr,te in GroupKFold(5).split(d,y,d.economycode):
        m=lgb.LGBMClassifier(**params).fit(d[feats].iloc[tr],y[tr],sample_weight=w[tr]); oof[te]=m.predict_proba(d[feats].iloc[te])[:,1]
    d['p']=oof; auc=roc_auc_score(y,oof,sample_weight=w); thr=wq(oof,w,0.70); d['s']=(oof>=thr).astype(int)
    print(yr,"AUC (comparable features, country held out):",round(auc,4))
    for gname,c in groups.items():
        dd=d[d[c].notna()]
        a=dd[dd[c]==1]; b=dd[dd[c]==0]
        sr=lambda x: np.average(x.s,weights=x.wgt); tp=lambda x: np.average(x.s[x.merchantpay_dig==1],weights=x.wgt[x.merchantpay_dig==1])
        rows.append(dict(year=yr,group=gname,AUC=auc,sel_dis=sr(a),sel_adv=sr(b),sel_ratio=sr(a)/sr(b),TPR_diff=tp(a)-tp(b),n_group=len(dd)))
    d[['wpid_random','economycode','segment','p']].to_csv(W+f'/.cache/rob_{yr}.csv',index=False)
fr=pd.DataFrame(rows); print("\nFairness, comparable model, 2021 vs 2024:\n", fr.round(3).to_string(index=False))
fr.to_csv('analysis/fairness_2021_vs_2024_comparable.csv',index=False)
pd.DataFrame([{'year':yr,'respondents':len(d),'economies':d.economycode.nunique()} for yr,d in out.items()]).to_csv('analysis/robustness_samples.csv',index=False)


# ---------------------------------------------------------------------
leak = ['wage_digital','transfer_digital','utility_digital','remit_account']
feats_any = [f for f in demo+access+behav+country if f not in leak]
md['p_any'], auc_any = cv(feats_any,'anydigpayment')
md_any = md.copy(); md_any['merchantpay_dig']=md_any['anydigpayment']
thr_a = wq(md.p_any.values, md.wgt.values, 0.50)
aa = audit(md_any,'p_any',thr_a); aa.insert(1,'outcome','Any digital payment (top 50% targeted; outcome-defining channels excluded)')
print("AUC anydigpayment without outcome-defining features:", round(auc_any,4))
print(aa[['group','sel_dis','sel_adv','sel_ratio','TPR_diff','FPR_diff']].round(3).to_string(index=False))
aa.to_csv('analysis/fairness_audit_anydigpayment_2024.csv', index=False)
pd.DataFrame({'model':['LightGBM, merchant payment','LightGBM without sensitive attributes','LightGBM, any digital payment (outcome-defining channels excluded)'],'AUC_country_heldout':[0.9323,auc_u,auc_any]}).round(4).to_csv('analysis/model_auc_variants_2024.csv',index=False)
# fairness figure
from figstyle import *
import pathlib
import matplotlib.pyplot as plt
from PIL import Image
apply_figure_style(sizes=(9,8,7))
gnames = list(groups)[::-1]
fig, axs = plt.subplots(1,2, figsize=(6.6,3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
cols = {'Full model':'#1f5fa8','Without sensitive attributes':'#9a9a9a','Equal-opportunity thresholds':'#d08a2c'}
off = {'Full model':0.22,'Without sensitive attributes':0,'Equal-opportunity thresholds':-0.22}
yy = np.arange(len(gnames))
b = base.set_index('group'); u = ua.set_index('group'); mt = mit.set_index('group')
ax=axs[0]
ax.axvspan(0.8,1.25,color='#eeeeee',zorder=0); ax.axvline(1,color='#555555',lw=0.8)
ax.errorbar(b.loc[gnames,'sel_ratio'], yy+off['Full model'], xerr=[b.loc[gnames,'sel_ratio']-b.loc[gnames,'sel_ratio_lo'], b.loc[gnames,'sel_ratio_hi']-b.loc[gnames,'sel_ratio']], fmt='o', color=cols['Full model'], ms=5, capsize=0, lw=1.2)
ax.plot(u.loc[gnames,'sel_ratio'], yy+off['Without sensitive attributes'], 's', color=cols['Without sensitive attributes'], ms=5)
ax.plot(mt.loc[gnames,'sel_ratio'], yy+off['Equal-opportunity thresholds'], 'D', color=cols['Equal-opportunity thresholds'], ms=4.5)
ax.set_yticks(yy); ax.set_yticklabels(gnames); ax.set_xlim(0,1.25); ax.set_xlabel('Selection ratio (group ÷ rest)')
ax.set_title('Targeting selects disadvantaged groups less', loc='left'); ax.text(1.02,len(gnames)-0.45,'≥0.8 band',fontsize=7,color='#555555')
panel_letter(ax,'a', dx=-0.62)
ax=axs[1]; ax.axvline(0,color='#555555',lw=0.8)
ax.errorbar(100*b.loc[gnames,'TPR_diff'], yy+off['Full model'], xerr=[100*(b.loc[gnames,'TPR_diff']-b.loc[gnames,'TPR_diff_lo']), 100*(b.loc[gnames,'TPR_diff_hi']-b.loc[gnames,'TPR_diff'])], fmt='o', color=cols['Full model'], ms=5, capsize=0, lw=1.2, label='Full model (95% CI)')
ax.plot(100*u.loc[gnames,'TPR_diff'], yy+off['Without sensitive attributes'], 's', color=cols['Without sensitive attributes'], ms=5, label='Without sensitive attributes')
ax.plot(100*(mt.loc[gnames,'TPR_dis']-mt.loc[gnames,'TPR_adv']), yy+off['Equal-opportunity thresholds'], 'D', color=cols['Equal-opportunity thresholds'], ms=4.5, label='Equal-opportunity thresholds')
ax.set_xlabel('Gap in adopters reached (pp)'); ax.set_xlim(-45,5)
ax.set_title('Adopters in these groups are missed', loc='left'); panel_letter(ax,'b', dx=-0.06)
fig.legend(loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5,-0.13), handletextpad=0.3, columnspacing=1.2)
# Methods: fairness_targeting_2024.png
# 1. Out-of-fold LightGBM predictions of digital merchant payment (countries held out), clean 2024 sample.
# 2. Targeting rule selects the 30% of adults with the highest predicted probability (survey-weighted).
# 3. (a) Weighted selection rate of each group divided by that of the rest; (b) difference in share of actual adopters selected (true-positive rate), percentage points.
# 4. 95% intervals from 200 bootstrap resamples of countries (full model only).
# 5. Grey squares: model retrained without gender, age, education, income and rural; orange diamonds: group-specific thresholds equalising true-positive rates.
fig.savefig('fairness_targeting_2024.png')
saved_dpi = round(Image.open("fairness_targeting_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("fairness_targeting_2024.png").size[0]/saved_dpi,2)
found = render_check(fig, final_width_in=sw, min_pt=7); print("layout check:", sw, "in wide;", {k:v for k,v in found.items() if v} or "nothing found")
plt.close(fig)


# ---------------------------------------------------------------------
apply_figure_style(sizes=(9,8,7))
fig, axs = plt.subplots(1,2, figsize=(6.5,3.4), sharey=True, gridspec_kw=dict(wspace=0.12))
ax=axs[0]
ax.axvspan(0.8,1.25,color='#eeeeee',zorder=0); ax.axvline(1,color='#555555',lw=0.8)
ax.errorbar(b.loc[gnames,'sel_ratio'], yy+off['Full model'], xerr=[b.loc[gnames,'sel_ratio']-b.loc[gnames,'sel_ratio_lo'], b.loc[gnames,'sel_ratio_hi']-b.loc[gnames,'sel_ratio']], fmt='o', color=cols['Full model'], ms=5, capsize=0, lw=1.2)
ax.plot(u.loc[gnames,'sel_ratio'], yy+off['Without sensitive attributes'], 's', color=cols['Without sensitive attributes'], ms=5)
ax.plot(mt.loc[gnames,'sel_ratio'], yy+off['Equal-opportunity thresholds'], 'D', color=cols['Equal-opportunity thresholds'], ms=4.5)
ax.set_yticks(yy); ax.set_yticklabels(gnames); ax.set_xlim(0,1.25); ax.set_xlabel('Selection ratio (group ÷ rest)')
ax.set_title('Selected less often', loc='left')
ax.text(1.025, -0.55, 'four-fifths\nrule band', fontsize=7, color='#555555', va='bottom')
panel_letter(ax,'a', dx=-0.75)
ax=axs[1]; ax.axvline(0,color='#555555',lw=0.8)
ax.errorbar(100*b.loc[gnames,'TPR_diff'], yy+off['Full model'], xerr=[100*(b.loc[gnames,'TPR_diff']-b.loc[gnames,'TPR_diff_lo']), 100*(b.loc[gnames,'TPR_diff_hi']-b.loc[gnames,'TPR_diff'])], fmt='o', color=cols['Full model'], ms=5, capsize=0, lw=1.2, label='Full model (95% CI)')
ax.plot(100*u.loc[gnames,'TPR_diff'], yy+off['Without sensitive attributes'], 's', color=cols['Without sensitive attributes'], ms=5, label='Without sensitive attributes')
ax.plot(100*(mt.loc[gnames,'TPR_dis']-mt.loc[gnames,'TPR_adv']), yy+off['Equal-opportunity thresholds'], 'D', color=cols['Equal-opportunity thresholds'], ms=4.5, label='Equal-opportunity thresholds')
ax.set_xlabel('Gap in adopters reached (pp)'); ax.set_xlim(-45,5)
ax.set_title('Their adopters missed more', loc='left'); panel_letter(ax,'b', dx=-0.08)
fig.legend(loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5,-0.12), handletextpad=0.3, columnspacing=1.0)
fig.suptitle('Model-based FinTech targeting under-serves disadvantaged adults', x=0.02, ha='left', y=1.03, fontsize=9)
# Methods: fairness_targeting_2024.png
# 1. Out-of-fold LightGBM predictions of digital merchant payment (countries held out), clean 2024 sample.
# 2. Targeting rule selects the 30% of adults with the highest predicted probability (survey-weighted).
# 3. (a) Weighted selection rate of each group divided by that of the rest; (b) difference in share of actual adopters selected (true-positive rate), percentage points.
# 4. 95% intervals from 200 bootstrap resamples of countries (full model only).
# 5. Grey squares: model retrained without gender, age, education, income and rural; orange diamonds: group-specific thresholds equalising true-positive rates.
fig.savefig('fairness_targeting_2024.png')
saved_dpi = round(Image.open("fairness_targeting_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("fairness_targeting_2024.png").size[0]/saved_dpi,2)
found = render_check(fig, final_width_in=sw, min_pt=7); print("layout check:", sw, "in wide;", {k:v for k,v in found.items() if v} or "nothing found")
plt.close(fig)


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
raw = pd.read_csv('findex/findex_analysis_sample.csv', low_memory=False)
num=lambda d,c: pd.to_numeric(d[c],errors='coerce')
def build(d, yr):
    F=pd.DataFrame(index=d.index)
    F['acct_fin']=num(d,'account_fin'); F['acct_mobile']=num(d,'account_mob').fillna(0); F['debit_card']=num(d,'fin2')
    F['saved']=num(d,'saved'); F['borrowed']=num(d,'borrowed')
    rc=lambda c,bad: num(d,c).where(num(d,c)!=bad)
    rw=rc('receive_wages',5); F['wage_digital']=(rw==1).astype(float).where(rw.notna()); F['wage_cash']=rw.isin([2,3]).astype(float).where(rw.notna())
    rt=rc('receive_transfers',5); F['transfer_digital']=(rt==1).astype(float).where(rt.notna())
    ra=rc('receive_agriculture',5); F['agri_cash']=ra.isin([2,3]).astype(float).where(ra.notna())
    pu=rc('pay_utilities',5); F['utility_digital']=(pu==1).astype(float).where(pu.notna()); F['utility_cash']=pu.isin([2,3]).astype(float).where(pu.notna())
    if yr==2021:
        rm=rc('remittances',6); F['remit_account']=(rm==1).astype(float).where(rm.notna()); F['has_phone']=num(d,'mobileowner'); F['internet']=num(d,'internetaccess')
    else:
        rm=rc('domestic_remittances',4); F['remit_account']=(rm==1).astype(float).where(rm.notna()); F['has_phone']=num(d,'con1'); F['internet']=num(d,'con24')
    return F
seg_vars=['acct_fin','acct_mobile','debit_card','saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account','has_phone','internet']
fair=['female','age','educ','inc_q','poor40','in_workforce']
D={}
for yr in (2021,2024):
    d=raw[raw.year==yr].copy(); F=build(d,yr)
    for c in seg_vars: d[c]=F[c]
    for c in fair+['merchantpay_dig']: d[c]=num(d,c)
    need=seg_vars+fair+['merchantpay_dig']
    sm=d.groupby('economy')[need].apply(lambda g: g.isna().mean()); d=d[~d.economy.isin(sm[(sm>=0.9).any(axis=1)].index)].dropna(subset=need); D[yr]=d
# 2024 reference: main segment labels from the full analysis
ref = pd.read_csv('analysis/segment_assignments_2024.csv')
d24 = D[2024].merge(ref[['wpid_random','segment']], on='wpid_random', how='inner')
cent24 = d24.groupby('segment').apply(lambda g: pd.Series(np.average(g[seg_vars],axis=0,weights=g.wgt),index=seg_vars))
d21=D[2021]; X=d21[seg_vars].values; w=d21.wgt.values
km=KMeans(5,n_init=20,random_state=0).fit(X,sample_weight=w)
C21=pd.DataFrame(km.cluster_centers_,columns=seg_vars)
cost=((C21.values[:,None,:]-cent24.values[None,:,:])**2).sum(-1); r,c=linear_sum_assignment(cost)
map21={r_:cent24.index[c_] for r_,c_ in zip(r,c)}; d21['segment']=pd.Series(km.labels_,index=d21.index).map(map21)
print("centroid distance of each matched 2021 cluster:", {map21[r_]:round(float(np.sqrt(cost[r_,c_])),2) for r_,c_ in zip(r,c)})
# also: 2021 respondents assigned to nearest 2024 centroid (fixed-definition shares)
dist=((X[:,None,:]-cent24.values[None,:,:])**2).sum(-1); d21['segment_fixed']=cent24.index[dist.argmin(1)]
print("agreement between own-clustering and fixed 2024 definitions (ARI):", round(adjusted_rand_score(d21.segment,d21.segment_fixed),3))
segorder=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
def prof(d,col):
    return d.groupby(col).apply(lambda g: pd.Series({'share_pct':g.wgt.sum()/d.wgt.sum()*100, **{c:np.average(g[c],weights=g.wgt)*100 for c in ['acct_fin','acct_mobile','debit_card','internet','merchantpay_dig','female','poor40']}})).reindex(segorder)
out=pd.concat({'2021 (own clusters, matched)':prof(d21,'segment'),'2021 (2024 definitions)':prof(d21,'segment_fixed'),'2024':prof(d24,'segment')},axis=1).round(1)
print(out.T.to_string())
out.to_csv('analysis/segments_2021_vs_2024_comparable.csv')


# ---------------------------------------------------------------------
apply_figure_style(sizes=(9,8,7))
fig, axs = plt.subplots(1,2, figsize=(6.5,3.4), sharey=True, gridspec_kw=dict(wspace=0.12))
ax=axs[0]
ax.axvspan(0.8,1.25,color='#eeeeee',zorder=0); ax.axvline(1,color='#555555',lw=0.8)
ax.errorbar(b.loc[gnames,'sel_ratio'], yy+off['Full model'], xerr=[b.loc[gnames,'sel_ratio']-b.loc[gnames,'sel_ratio_lo'], b.loc[gnames,'sel_ratio_hi']-b.loc[gnames,'sel_ratio']], fmt='o', color=cols['Full model'], ms=5, capsize=0, lw=1.2)
ax.plot(u.loc[gnames,'sel_ratio'], yy+off['Without sensitive attributes'], 's', color=cols['Without sensitive attributes'], ms=5)
ax.plot(mt.loc[gnames,'sel_ratio'], yy+off['Equal-opportunity thresholds'], 'D', color=cols['Equal-opportunity thresholds'], ms=4.5)
ax.set_yticks(yy); ax.set_yticklabels(gnames); ax.set_xlim(0,1.25); ax.set_ylim(-0.6, len(gnames)-0.1); ax.set_xlabel('Selection ratio (group ÷ rest)')
ax.set_title('Selected less often', loc='left')
ax.text(1.03, 1.0, 'four-fifths\nrule band', fontsize=7, color='#555555', va='center')
panel_letter(ax,'a', dx=-0.75)
ax=axs[1]; ax.axvline(0,color='#555555',lw=0.8)
ax.errorbar(100*b.loc[gnames,'TPR_diff'], yy+off['Full model'], xerr=[100*(b.loc[gnames,'TPR_diff']-b.loc[gnames,'TPR_diff_lo']), 100*(b.loc[gnames,'TPR_diff_hi']-b.loc[gnames,'TPR_diff'])], fmt='o', color=cols['Full model'], ms=5, capsize=0, lw=1.2, label='Full model (95% CI)')
ax.plot(100*u.loc[gnames,'TPR_diff'], yy+off['Without sensitive attributes'], 's', color=cols['Without sensitive attributes'], ms=5, label='Without sensitive attributes')
ax.plot(100*(mt.loc[gnames,'TPR_dis']-mt.loc[gnames,'TPR_adv']), yy+off['Equal-opportunity thresholds'], 'D', color=cols['Equal-opportunity thresholds'], ms=4.5, label='Equal-opportunity thresholds')
ax.set_xlabel('Gap in adopters reached (pp)'); ax.set_xlim(-45,5)
ax.set_title('Their adopters missed more', loc='left'); panel_letter(ax,'b', dx=-0.08)
fig.legend(loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5,-0.12), handletextpad=0.3, columnspacing=1.0)
fig.suptitle('Model-based FinTech targeting under-serves disadvantaged adults', x=0.02, ha='left', y=1.03, fontsize=9)
# Methods: fairness_targeting_2024.png
# 1. Out-of-fold LightGBM predictions of digital merchant payment (countries held out), clean 2024 sample.
# 2. Targeting rule selects the 30% of adults with the highest predicted probability (survey-weighted).
# 3. (a) Weighted selection rate of each group divided by that of the rest; (b) difference in share of actual adopters selected (true-positive rate), percentage points.
# 4. 95% intervals from 200 bootstrap resamples of countries (full model only).
# 5. Grey squares: model retrained without gender, age, education, income and rural; orange diamonds: group-specific thresholds equalising true-positive rates.
fig.savefig('fairness_targeting_2024.png')
saved_dpi = round(Image.open("fairness_targeting_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("fairness_targeting_2024.png").size[0]/saved_dpi,2)
found = render_check(fig, final_width_in=sw, min_pt=7); print("layout check:", sw, "in wide;", {k:v for k,v in found.items() if v} or "nothing found")
plt.close(fig)
