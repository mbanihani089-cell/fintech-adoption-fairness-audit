"""First-round LightGBM model, logit benchmark and SHAP (35 features).

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os, lightgbm as lgb, warnings
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
warnings.filterwarnings('ignore')
md = pd.read_csv('analysis/model_data_2024.csv')
sg = pd.read_csv('analysis/segment_assignments_2024.csv')
md = md.merge(sg[['wpid_random','segment_id','segment']], on='wpid_random', how='left')
assert md.segment.notna().all()
demo = ['female','age','educ','inc_q','in_workforce','rural']
access = ['acct_fin','acct_mobile','debit_card','has_phone','smartphone','internet_7d']
behav = ['saved','borrowed','wage_digital','wage_cash','transfer_digital','agri_cash','utility_digital','utility_cash','remit_account']
country = ['log_gdppc_ppp','gdp_growth','inflation','internet_users_pct','mobile_subs_per100','private_credit_gdp','bank_branches_per100k','atms_per100k','urban_pop_pct','female_lfp','wgi_regulatory_quality','wgi_rule_of_law','wgi_gov_effectiveness','wgi_control_corruption']
feats = demo+access+behav+country
y = md.merchantpay_dig.astype(int).values; w = md.wgt.values; g = md.economycode.values
X = md[feats]
params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)
oof_gbm = np.zeros(len(md)); oof_log = np.zeros(len(md)); fold = np.zeros(len(md),int)
for k,(tr,te) in enumerate(GroupKFold(5).split(X,y,g)):
    m = lgb.LGBMClassifier(**params).fit(X.iloc[tr], y[tr], sample_weight=w[tr]); oof_gbm[te]=m.predict_proba(X.iloc[te])[:,1]
    lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000)).fit(X.iloc[tr], y[tr], logisticregression__sample_weight=w[tr])
    oof_log[te]=lr.predict_proba(X.iloc[te])[:,1]; fold[te]=k
def metr(p):
    return dict(AUC=roc_auc_score(y,p,sample_weight=w), PR_AUC=average_precision_score(y,p,sample_weight=w),
                Brier=brier_score_loss(y,p,sample_weight=w), LogLoss=log_loss(y,p,sample_weight=w))
perf = pd.DataFrame({'LightGBM':metr(oof_gbm),'Logistic regression':metr(oof_log)}).T.round(4)
# per-fold AUC spread
fa = pd.DataFrame([{ 'fold':k,'LightGBM':roc_auc_score(y[fold==k],oof_gbm[fold==k],sample_weight=w[fold==k]),'Logistic regression':roc_auc_score(y[fold==k],oof_log[fold==k],sample_weight=w[fold==k])} for k in range(5)])
perf['AUC_fold_sd']=[fa.LightGBM.std(), fa['Logistic regression'].std()]
perf['n']=len(md); perf['economies']=md.economycode.nunique(); perf['positive_rate_weighted']=round(np.average(y,weights=w),4)
print(perf.to_string()); print(fa.round(3).to_string(index=False))
perf.to_csv('analysis/model_performance_2024.csv')
md['p_gbm']=oof_gbm; md['p_logit']=oof_log; md['cv_fold']=fold
os.makedirs(ROOT+'/.cache', exist_ok=True)
md.to_csv(ROOT+'/.cache/md_with_oof.csv', index=False)
final = lgb.LGBMClassifier(**params).fit(X, y, sample_weight=w)
final.booster_.save_model(ROOT+'/.cache/lgbm_final.txt')


# ---------------------------------------------------------------------
seg_s = md.loc[samp.index,'segment']
segtab = S.abs().groupby(seg_s).mean()
top = glob.index[:12]
seg_out = segtab[top].T; seg_out.index=[nice[f] for f in top]; seg_out.round(4).to_csv('analysis/shap_by_segment_2024.csv')
print("mean |SHAP| by segment (top 12):\n", seg_out.round(3).to_string())
signed = S[demo].groupby(seg_s).mean().round(3); signed.columns=[nice[c] for c in demo]
print("\nmean signed SHAP of demographics by segment:\n", signed.to_string())
# direction of binary demographics: mean SHAP when 1 vs 0
for f in ['female','rural','in_workforce']:
    print(f, "mean SHAP if 1:", round(S.loc[samp[f]==1,f].mean(),3), "| if 0:", round(S.loc[samp[f]==0,f].mean(),3))
for f in ['inc_q','educ']:
    print(f, S[f].groupby(samp[f]).mean().round(3).to_dict())
samp2 = samp.assign(segment=seg_s); S.to_csv(W+'/.cache/shap_sample.csv'); samp2[feats+['segment','wgt','merchantpay_dig']].to_csv(W+'/.cache/shap_sample_X.csv')


# ---------------------------------------------------------------------
from figstyle import *
import os, pathlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
apply_figure_style(sizes=(9,8,7))
gcol = {'Access':'#1f5fa8','Behaviour':'#5aa0d6','Country':'#9a9a9a','Demographic':'#d08a2c'}
t15 = glob.index[:15][::-1]
segorder = ['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
seghdr = ['Offline and\nexcluded','Connected but\nunbanked','Banked,\ncash-reliant','Mobile-money\nusers','Digitally\nintegrated']
fig = plt.figure(figsize=(6.4, 5.4))
gs = fig.add_gridspec(1,2, width_ratios=[1,1.25], wspace=1.15)
ax = fig.add_subplot(gs[0])
ax.barh(range(15), glob[t15].values, color=[gcol[grp[f]] for f in t15], height=0.7)
ax.set_yticks(range(15)); ax.set_yticklabels([nice[f] for f in t15])
ax.set_xlabel('Mean |SHAP| (log-odds)'); ax.margins(y=0.02)
ax.set_title('Access to accounts dominates', loc='left')
ax.legend(handles=[Patch(color=gcol[k],label=k) for k in ['Access','Behaviour','Demographic','Country']], loc='lower right', frameon=False, fontsize=8, handlelength=1)
panel_letter(ax,'a')
ax2 = fig.add_subplot(gs[1])
H = segtab.loc[segorder, top].T.values
im = ax2.imshow(H, cmap='Blues', vmin=0, vmax=H.max(), aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H[i,j]; ax2.text(j,i,f"{v:.2f}",ha='center',va='center',fontsize=7,color='white' if v>0.6*H.max() else 'black')
ax2.set_yticks(range(len(top))); ax2.set_yticklabels([nice[f] for f in top])
ax2.set_xticks(range(5)); ax2.set_xticklabels(seghdr, rotation=0)
ax2.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0); ax2.tick_params(axis='y', length=0)
for s in ax2.spines.values(): s.set_visible(False)
ax2.set_title('Mobile money matters most for mobile-money users', loc='left', pad=34)
panel_letter(ax2,'b', dy=1.16)
# Methods: shap_drivers_2024.png
# 1. LightGBM classifier for digital merchant payment, trained on the clean 2024 sample with survey weights (35 features).
# 2. SHAP values from TreeExplainer on the final model, for a sample of up to 3,000 adults per segment.
# 3. (a) Mean absolute SHAP value per feature, top 15, coloured by feature group.
# 4. (b) Mean absolute SHAP value of the 12 globally most important features within each segment.
fig.savefig('shap_drivers_2024.png')
saved_dpi = round(Image.open("shap_drivers_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("shap_drivers_2024.png").size[0]/saved_dpi,2)
found = render_check(fig, final_width_in=sw, min_pt=7); print("layout check:", sw, "in wide;", {k:v for k,v in found.items() if v} or "nothing found")
plt.close(fig)


# ---------------------------------------------------------------------
apply_figure_style(sizes=(9,8,7))
fig = plt.figure(figsize=(5.6, 8.6))
gs = fig.add_gridspec(2,1, height_ratios=[1,1.05], hspace=0.42)
ax = fig.add_subplot(gs[0])
ax.barh(range(15), glob[t15].values, color=[gcol[grp[f]] for f in t15], height=0.7)
ax.set_yticks(range(15)); ax.set_yticklabels([nice[f] for f in t15])
ax.set_xlabel('Mean |SHAP| (log-odds)'); ax.margins(y=0.02)
ax.set_title('Access to accounts dominates the prediction', loc='left')
ax.legend(handles=[Patch(color=gcol[k],label=k) for k in ['Access','Behaviour','Demographic','Country']], loc='lower right', frameon=False, fontsize=8, handlelength=1)
panel_letter(ax,'a', dx=-0.62)
ax2 = fig.add_subplot(gs[1])
im = ax2.imshow(H, cmap='Blues', vmin=0, vmax=H.max(), aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H[i,j]; ax2.text(j,i,f"{v:.2f}",ha='center',va='center',fontsize=7,color='white' if v>0.6*H.max() else 'black')
ax2.set_yticks(range(len(top))); ax2.set_yticklabels([nice[f] for f in top])
ax2.set_xticks(range(5)); ax2.set_xticklabels(seghdr)
ax2.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0); ax2.tick_params(axis='y', length=0)
for s in ax2.spines.values(): s.set_visible(False)
ax2.set_title('Mobile money drives prediction most among mobile-money users', loc='left', pad=30)
panel_letter(ax2,'b', dx=-0.62, dy=1.12)
cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02); cb.set_label('Mean |SHAP|'); cb.outline.set_visible(False)
# Methods: shap_drivers_2024.png
# 1. LightGBM classifier for digital merchant payment, trained on the clean 2024 sample with survey weights (35 features).
# 2. SHAP values from TreeExplainer on the final model, for a sample of up to 3,000 adults per segment.
# 3. (a) Mean absolute SHAP value per feature, top 15, coloured by feature group.
# 4. (b) Mean absolute SHAP value of the 12 globally most important features within each segment.
fig.savefig('shap_drivers_2024.png')
saved_dpi = round(Image.open("shap_drivers_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("shap_drivers_2024.png").size[0]/saved_dpi,2)
found = render_check(fig, final_width_in=sw, min_pt=7); print("layout check:", sw, "in wide;", {k:v for k,v in found.items() if v} or "nothing found")
plt.close(fig)


# ---------------------------------------------------------------------
import re
src = pathlib.Path  # no-op
apply_figure_style(sizes=(9,8,7))
fig = plt.figure(figsize=(5.1, 8.6))
gs = fig.add_gridspec(2,1, height_ratios=[1,1.05], hspace=0.42)
ax = fig.add_subplot(gs[0])
ax.barh(range(15), glob[t15].values, color=[gcol[grp[f]] for f in t15], height=0.7)
ax.set_yticks(range(15)); ax.set_yticklabels([nice[f] for f in t15])
ax.set_xlabel('Mean |SHAP| (log-odds)'); ax.margins(y=0.02)
ax.set_title('Access to accounts dominates the prediction', loc='left')
ax.legend(handles=[Patch(color=gcol[k],label=k) for k in ['Access','Behaviour','Demographic','Country']], loc='lower right', frameon=False, fontsize=8, handlelength=1)
panel_letter(ax,'a', dx=-0.68)
ax2 = fig.add_subplot(gs[1])
im = ax2.imshow(H, cmap='Blues', vmin=0, vmax=H.max(), aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H[i,j]; ax2.text(j,i,f"{v:.2f}",ha='center',va='center',fontsize=7,color='white' if v>0.6*H.max() else 'black')
ax2.set_yticks(range(len(top))); ax2.set_yticklabels([nice[f] for f in top])
ax2.set_xticks(range(5)); ax2.set_xticklabels(seghdr)
ax2.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0); ax2.tick_params(axis='y', length=0)
for s in ax2.spines.values(): s.set_visible(False)
ax2.set_title('Mobile money drives prediction most\namong mobile-money users', loc='left', pad=30)
panel_letter(ax2,'b', dx=-0.68, dy=1.16)
cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02); cb.set_label('Mean |SHAP|'); cb.outline.set_visible(False)
# Methods: shap_drivers_2024.png
# 1. LightGBM classifier for digital merchant payment, trained on the clean 2024 sample with survey weights (35 features).
# 2. SHAP values from TreeExplainer on the final model, for a sample of up to 3,000 adults per segment.
# 3. (a) Mean absolute SHAP value per feature, top 15, coloured by feature group.
# 4. (b) Mean absolute SHAP value of the 12 globally most important features within each segment.
fig.savefig('shap_drivers_2024.png')
saved_dpi = round(Image.open("shap_drivers_2024.png").info.get("dpi",(0,))[0],1) or 400
sw = round(Image.open("shap_drivers_2024.png").size[0]/saved_dpi,2)
found = render_check(fig, final_width_in=sw, min_pt=7); print("layout check:", sw, "in wide;", {k:v for k,v in found.items() if v} or "nothing found")
plt.close(fig)
