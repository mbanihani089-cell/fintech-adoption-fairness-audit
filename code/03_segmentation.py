"""K-means consumer segmentation and segment profiles.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
num = lambda c: pd.to_numeric(d24[c], errors='coerce')
for c in ['receive_wages','receive_transfers','receive_pensions','receive_agriculture','pay_utilities']:
    d24[c] = num(c).where(num(c)!=5)
d24['domestic_remittances'] = num('domestic_remittances').where(num('domestic_remittances')!=4)
F = pd.DataFrame(index=d24.index)
F['acct_fin']   = num('account_fin')
F['acct_mobile']= num('account_mob').fillna(0)   # not asked where mobile money is not offered
F['debit_card'] = num('fin2')
F['saved']      = num('saved'); F['borrowed'] = num('borrowed')
F['wage_digital']= (d24.receive_wages==1).astype(float).where(d24.receive_wages.notna())
F['wage_cash']   = d24.receive_wages.isin([2,3]).astype(float).where(d24.receive_wages.notna())
F['transfer_digital']=(d24.receive_transfers==1).astype(float).where(d24.receive_transfers.notna())
F['agri_cash']   = d24.receive_agriculture.isin([2,3]).astype(float).where(d24.receive_agriculture.notna())
F['utility_digital']=(d24.pay_utilities==1).astype(float).where(d24.pay_utilities.notna())
F['utility_cash']=d24.pay_utilities.isin([2,3]).astype(float).where(d24.pay_utilities.notna())
F['remit_account']=(d24.domestic_remittances==1).astype(float).where(d24.domestic_remittances.notna())
F['has_phone']  = num('con1')
F['smartphone'] = (num('con9')==1).astype(float).where(num('con1').notna())
F['internet_7d']= num('con24')
F['has_id']     = num('fin46')
print("missing share per feature:\n", F.isna().mean().round(3).to_string())
ok = F.notna().all(axis=1) & num('merchantpay_dig').notna()
print("complete cases:", ok.sum(), "of", len(F))
X = F[ok].values; w = d24.loc[ok,'wgt'].values
rng = np.random.default_rng(42); sub = rng.choice(len(X), 20000, replace=False)
res=[]
for k in range(3,9):
    labs=[]; 
    for s in range(5):
        km = KMeans(k, n_init=10, random_state=s).fit(X, sample_weight=w); labs.append(km.labels_)
    sil = silhouette_score(X[sub], labs[0][sub], metric='hamming')
    ari = np.mean([adjusted_rand_score(labs[0], l) for l in labs[1:]])
    res.append((k, round(sil,3), round(ari,3), round(km.inertia_,0)))
    print(k, "silhouette", round(sil,3), "seed-stability ARI", round(ari,3))
seg_choice = pd.DataFrame(res, columns=['k','silhouette_hamming','stability_ARI','inertia'])
os.makedirs('analysis', exist_ok=True); seg_choice.to_csv('analysis/segment_k_selection.csv', index=False)


# ---------------------------------------------------------------------
chk = F.copy(); chk['economy']=d24.economy
for c in ['female','age','educ','inc_q','in_workforce','rural','merchantpay_dig','anydigpayment']: chk[c]=pd.to_numeric(d24[c],errors='coerce')
by = chk.groupby('economy').apply(lambda g: g.isna().mean()).mul(100).round(0)
cols_hi = [c for c in chk.columns if c!='economy' and chk[c].isna().mean()>0.005]
print("variables with >0.5% missing:", cols_hi)
whole = by[cols_hi][(by[cols_hi]>=90).any(axis=1)]
print("\nEconomies where a variable is (almost) entirely missing (>=90%):\n", whole.loc[:, (whole>=90).any()].to_string())
part = by[cols_hi][((by[cols_hi]>=5)&(by[cols_hi]<90)).any(axis=1)]
print("\nEconomies with partial (5-90%) missingness:\n", part.loc[:, ((part>=5)&(part<90)).any()].to_string())
print("\nOverall item missing % outside whole-country gaps:")
mask_whole = chk.economy.isin(whole.index)
print(chk[~mask_whole][cols_hi].isna().mean().mul(100).round(2).to_string())


# ---------------------------------------------------------------------
rules = {
 'Russian Federation':'outcome and saving/borrowing not asked',
 'Algeria':'payment-channel questions not asked','China':'payment-channel questions not asked',
 'Libya':'payment-channel questions not asked','Mauritius':'payment-channel questions not asked',
 'Ukraine':'payment-channel questions not asked','Lesotho':'income quintile not available (fairness group)'}
seg_vars = [c for c in F.columns if c!='has_id']
fair = ['female','age','educ','inc_q','poor40','in_workforce','rural']
clean = d24[~d24.economy.isin(rules)].copy()
for c in seg_vars: clean[c]=F.loc[clean.index,c]
clean['has_id']=F.loc[clean.index,'has_id']
for c in fair+['merchantpay_dig','anydigpayment']: clean[c]=pd.to_numeric(clean[c],errors='coerce')
n0=len(clean)
need = seg_vars+fair+['merchantpay_dig','anydigpayment','wgt']
miss_counts = clean[need].isna().sum(); miss_counts=miss_counts[miss_counts>0]
clean = clean.dropna(subset=need)
print("after dropping 7 economies:", n0, "respondents ->", len(clean), "after removing item non-response (", n0-len(clean), "rows,", round(100*(n0-len(clean))/n0,2), "%)")
print("item non-response removed by variable:\n", miss_counts.to_string())
print("economies:", clean.economycode.nunique())
for c in ['merchantpay_dig','anydigpayment','account','female','poor40','rural']:
    x=pd.to_numeric(clean[c],errors='coerce'); print(f"{c:16s} weighted % = {100*np.average(x==1,weights=clean.wgt):.1f}")
log = pd.DataFrame([{'step':'drop economy','economy':k,'reason':v,'respondents_removed':int((d24.economy==k).sum())} for k,v in rules.items()])
log = pd.concat([log, pd.DataFrame([{'step':'drop rows with item non-response on core variables','economy':'all','reason':'DK/refused or missing on segmentation, fairness or outcome variables','respondents_removed':n0-len(clean)}])])
log.to_csv('analysis/cleaning_log_2024.csv', index=False)
keep_cols = ['year','economy','economycode','regionwb','wpid_random','wgt']+fair+['age_group']+seg_vars+['has_id','account','dig_account','merchantpay_dig','anydigpayment','con21','con22','fin3']+[c for c in clean.columns if c in present.columns and c not in ('economycode','year')]
keep_cols = list(dict.fromkeys(keep_cols))
clean[keep_cols].to_csv('analysis/model_data_2024.csv', index=False)
print(len(keep_cols), "columns saved")


# ---------------------------------------------------------------------
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
md = pd.read_csv('analysis/model_data_2024.csv')
seg_vars = ['acct_fin','acct_mobile','debit_card','saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account','has_phone','smartphone','internet_7d']
X = md[seg_vars].values; w = md.wgt.values
rng = np.random.default_rng(42); sub = rng.choice(len(X), 20000, replace=False)
res=[]; fits={}
for k in range(3,8):
    labs=[KMeans(k, n_init=10, random_state=s).fit(X, sample_weight=w).labels_ for s in range(5)]
    fits[k]=labs[0]
    res.append(dict(k=k, silhouette=round(silhouette_score(X[sub], labs[0][sub], metric='hamming'),3),
                    stability_ARI=round(np.mean([adjusted_rand_score(labs[0],l) for l in labs[1:]]),3),
                    smallest_segment_pct=round(100*np.bincount(labs[0]).min()/len(X),1)))
sel = pd.DataFrame(res); print(sel.to_string(index=False)); sel.to_csv('analysis/segment_k_selection.csv', index=False)
def wmean(g, cols): return pd.Series({c: np.average(g[c], weights=g.wgt) for c in cols})
for k in (3,4,5):
    md[f'seg{k}']=fits[k]
    prof = md.groupby(f'seg{k}').apply(lambda g: wmean(g, seg_vars+['merchantpay_dig','anydigpayment','female','poor40','rural'])).mul(100).round(0)
    prof.insert(0,'share_pct',(md.groupby(f'seg{k}').wgt.sum()/md.wgt.sum()*100).round(1))
    print(f"\n--- k={k} profile (weighted %) ---\n", prof.T.to_string())


# ---------------------------------------------------------------------
from figstyle import *
import os, pathlib
import matplotlib.pyplot as plt
from PIL import Image
names = {0:'Connected but unbanked',1:'Offline and excluded',2:'Banked, cash-reliant',3:'Mobile-money users',4:'Digitally integrated'}
order = [1,0,2,3,4]
md['segment_id']=md.seg5; md['segment']=md.seg5.map(names)
md[['wpid_random','economycode','segment_id','segment']].to_csv('analysis/segment_assignments_2024.csv', index=False)
labels = {'acct_fin':'Account at financial institution','acct_mobile':'Mobile money account','debit_card':'Debit card','saved':'Saved (past year)','borrowed':'Borrowed (past year)',
 'wage_digital':'Wages into an account','wage_cash':'Wages in cash','transfer_digital':'Gov. transfer into an account','agri_cash':'Farm sales paid in cash',
 'utility_digital':'Utility bill paid from account','utility_cash':'Utility bill paid in cash','remit_account':'Domestic remittance via account',
 'has_phone':'Owns a mobile phone','smartphone':'Owns a smartphone','internet_7d':'Used internet (past 7 days)',
 'merchantpay_dig':'Digital merchant payment','anydigpayment':'Any digital payment','female':'Women','poor40':'Poorest 40%','rural':'Rural'}
cols = list(labels)
prof = md.groupby('seg5').apply(lambda g: pd.Series({c: 100*np.average(g[c],weights=g.wgt) for c in cols}))
share = md.groupby('seg5').wgt.sum()/md.wgt.sum()*100
n = md.groupby('seg5').size()
tab = prof.loc[order].T.rename(index=labels); tab.columns=[names[i] for i in order]
tab.loc['Share of adults (%)']=share.loc[order].values; tab.loc['Respondents (n)']=n.loc[order].values
tab.round(1).to_csv('analysis/segment_profiles_2024.csv')
print(tab.round(0).to_string())
# figure
apply_figure_style(sizes=(9,8,7))
M = prof.loc[order, cols].T.values
fig, ax = plt.subplots(figsize=(7.2, 6.6))
im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v=M[i,j]; ax.text(j,i,f"{v:.0f}",ha='center',va='center',fontsize=7,color='white' if v>60 else 'black')
for y in (14.5,16.5): ax.axhline(y,color='white',lw=3)
ax.set_yticks(range(len(cols))); ax.set_yticklabels([labels[c] for c in cols])
ax.set_xticks(range(5)); ax.set_xticklabels([f"{names[i]}\n{share[i]:.0f}% of adults" for i in order])
ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0); ax.tick_params(axis='y',length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("Five FinTech user segments differ most in accounts and connectivity", loc='left', pad=34)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('Weighted share of segment (%)'); cb.outline.set_visible(False)
# Methods: segment_profiles_2024.png
# 1. Clean 2024 Global Findex sample of adults in emerging economies (cleaning rules in cleaning_log_2024.csv).
# 2. Fifteen binary access and behaviour indicators (top block) clustered with k-means, survey weights as sample weights.
# 3. Five segments chosen by silhouette (Hamming) and stability across five random seeds.
# 4. Cells show survey-weighted percentages; outcomes (middle block) and demographics (bottom block) were not used to form segments.
fig.savefig('segment_profiles_2024.png')
import os, pathlib
found = render_check(fig, final_width_in=7.2, min_pt=7); findings={k:v for k,v in found.items() if v}
saved_dpi = round(Image.open("segment_profiles_2024.png").info.get("dpi",(0,))[0],1) or 400
print("layout check:", round(Image.open("segment_profiles_2024.png").size[0]/saved_dpi,2), "in wide;", findings or "nothing found")
plt.close(fig)


# ---------------------------------------------------------------------
apply_figure_style(sizes=(9,8,7))
hdr = {1:'Offline and\nexcluded',0:'Connected but\nunbanked',2:'Banked,\ncash-reliant',3:'Mobile-money\nusers',4:'Digitally\nintegrated'}
fig, ax = plt.subplots(figsize=(6.3, 6.6))
im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v=M[i,j]; ax.text(j,i,f"{v:.0f}",ha='center',va='center',fontsize=7,color='white' if v>60 else 'black')
for y in (14.5,16.5): ax.axhline(y,color='white',lw=3)
ax.set_yticks(range(len(cols))); ax.set_yticklabels([labels[c] for c in cols])
ax.set_xticks(range(5)); ax.set_xticklabels([f"{hdr[i]}\n({share[i]:.0f}%)" for i in order])
ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0); ax.tick_params(axis='y',length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("Five FinTech user segments differ most in accounts and connectivity", loc='left', pad=44)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label('Weighted share (%)'); cb.outline.set_visible(False)
# Methods: segment_profiles_2024.png
# 1. Clean 2024 Global Findex sample of adults in emerging economies (cleaning rules in cleaning_log_2024.csv).
# 2. Fifteen binary access and behaviour indicators (top block) clustered with k-means, survey weights as sample weights.
# 3. Five segments chosen by silhouette (Hamming) and stability across five random seeds.
# 4. Cells show survey-weighted percentages; outcomes (middle block) and demographics (bottom block) were not used to form segments.
# 5. Bracketed figures under each segment name are its weighted share of adults.
fig.savefig('segment_profiles_2024.png')
found = render_check(fig, final_width_in=7.2, min_pt=7); findings={k:v for k,v in found.items() if v}
saved_dpi = round(Image.open("segment_profiles_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("segment_profiles_2024.png").size[0]/saved_dpi,2)
found2 = render_check(fig, final_width_in=sw, min_pt=7); f2={k:v for k,v in found2.items() if v}
print("layout check:", sw, "in wide;", f2 or "nothing found")
plt.close(fig)
