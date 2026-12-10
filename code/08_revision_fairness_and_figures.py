"""Revision: fairness audit, held-out thresholds, targeting sweep and Figures 1 to 4.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
from figstyle import *
import os, pathlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
os.makedirs('figures_v2',exist_ok=True)
def check(fig,path):
    fig.savefig(path, dpi=500)
    dpi=round(Image.open(path).info.get("dpi",(0,))[0],1) or 500; sw=round(Image.open(path).size[0]/dpi,2)
    f=render_check(fig, final_width_in=sw, min_pt=7); print(path, "width", sw, "dpi", dpi, {k:v for k,v in f.items() if v} or "nothing found")
# Figure 1: segment profiles (equal-economy weights; population shares in header)
sp=pd.read_csv('analysis/segment_profiles_2024.csv',index_col=0); pw=pd.read_csv('analysis_v2/segment_shares_weighting.csv',header=[0,1],index_col=0)
cols=['Offline and excluded','Connected but unbanked','Banked, cash-reliant','Mobile-money users','Digitally integrated']
hdr=['Offline and\nexcluded','Connected but\nunbanked','Banked,\ncash-reliant','Mobile-money\nusers','Digitally\nintegrated']
rows=list(sp.index[:20]); M=sp.loc[rows,cols].values
apply_figure_style(sizes=(9,8,7))
fig,ax=plt.subplots(figsize=(5.1,6.6))
im=ax.imshow(M,cmap='Blues',vmin=0,vmax=100,aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v=M[i,j]; ax.text(j,i,f"{v:.0f}",ha='center',va='center',fontsize=7,color='white' if v>60 else 'black')
for yv in (14.5,16.5): ax.axhline(yv,color='white',lw=3)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
ax.set_xticks(range(5)); ax.set_xticklabels([f"{h}\n{float(sp.loc['Share of adults (%)',c]):.0f}% | {float(pw.loc[c,('Population-weighted','share')]):.0f}%" for h,c in zip(hdr,cols)])
ax.tick_params(axis='x',top=True,labeltop=True,bottom=False,labelbottom=False,length=0); ax.tick_params(axis='y',length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title('Segments differ most in accounts and connectivity',loc='left',pad=48)
cb=fig.colorbar(im,ax=ax,fraction=0.035,pad=0.02); cb.set_label('Weighted share (%)'); cb.outline.set_visible(False)
# Methods: figures_v2/fig1_segments.png
# 1. Clean 2024 Global Findex sample of adults in 79 emerging economies.
# 2. Fifteen binary access and behaviour indicators (top block) clustered with k-means, survey weights as sample weights, five segments.
# 3. Cells are survey-weighted percentages with economies weighted equally; outcomes (middle) and demographics (bottom) were not used to form segments.
# 4. Header gives each segment's share of adults with economies weighted equally, then weighted by adult population.
check(fig,'figures_v2/fig1_segments.png'); plt.close(fig)
# Figure 2: SHAP, prospecting model
gt=pd.read_csv('analysis_v2/shap_global_prospect.csv'); seg=pd.read_csv('analysis_v2/shap_by_segment_prospect.csv',index_col=0)
nice={'female':'Woman','age':'Age','educ':'Education level','inc_q':'Income quintile','in_workforce':'In workforce','rural':'Rural','acct_fin':'Account at financial institution','acct_mobile':'Mobile money account','has_phone':'Owns a mobile phone','smartphone':'Owns a smartphone','internet_7d':'Used internet (past 7 days)',
 'log_gdppc_ppp':'GDP per capita (log, PPP)','gdp_growth':'GDP growth','inflation':'Inflation','internet_users_pct':'Internet users (% pop.)','mobile_subs_per100':'Mobile subscriptions per 100','private_credit_gdp':'Private credit (% GDP)','bank_branches_per100k':'Bank branches per 100k','atms_per100k':'ATMs per 100k','urban_pop_pct':'Urban population (%)','female_lfp':'Female labour-force participation','wgi_regulatory_quality':'Regulatory quality (WGI)','wgi_rule_of_law':'Rule of law (WGI)','wgi_gov_effectiveness':'Government effectiveness (WGI)','wgi_control_corruption':'Control of corruption (WGI)'}
gcol={'Access':'#1f5fa8','Country':'#9a9a9a','Demographic':'#d08a2c'}
t=gt.head(15).iloc[::-1]
fig=plt.figure(figsize=(5.1,8.6)); gs=fig.add_gridspec(2,1,height_ratios=[1,1.05],hspace=0.42)
ax=fig.add_subplot(gs[0]); ax.barh(range(15),t.mean_abs_shap,color=[gcol[g] for g in t.group],height=0.7)
ax.set_yticks(range(15)); ax.set_yticklabels([nice[f] for f in t.feature]); ax.set_xlabel('Mean |SHAP| (log-odds)'); ax.margins(y=0.02)
ax.set_title('Account ownership drives the prospecting model',loc='left')
ax.legend(handles=[Patch(color=gcol[k],label=k) for k in ['Access','Demographic','Country']],loc='lower right',frameon=False,fontsize=8,handlelength=1)
panel_letter(ax,'a',dx=-0.68)
ax2=fig.add_subplot(gs[1]); H=seg[cols].values
im=ax2.imshow(H,cmap='Blues',vmin=0,vmax=H.max(),aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H[i,j]; ax2.text(j,i,f"{v:.2f}",ha='center',va='center',fontsize=7,color='white' if v>0.6*H.max() else 'black')
ax2.set_yticks(range(len(seg))); ax2.set_yticklabels([nice[f] for f in seg.index]); ax2.set_xticks(range(5)); ax2.set_xticklabels(hdr)
ax2.tick_params(axis='x',top=True,labeltop=True,bottom=False,labelbottom=False,length=0); ax2.tick_params(axis='y',length=0)
for s in ax2.spines.values(): s.set_visible(False)
ax2.set_title('Mobile money matters most\nfor mobile-money users',loc='left',pad=30); panel_letter(ax2,'b',dx=-0.68,dy=1.16)
cb=fig.colorbar(im,ax=ax2,fraction=0.04,pad=0.02); cb.set_label('Mean |SHAP|'); cb.outline.set_visible(False)
# Methods: figures_v2/fig2_shap.png
# 1. Prospecting LightGBM model (25 pre-contact features), hyperparameters tuned inside country-grouped folds, fitted on the clean 2024 sample.
# 2. SHAP values from TreeExplainer for a simple random sample of 15,000 adults; means use survey weights.
# 3. (a) Mean absolute SHAP value of the 15 most important features, coloured by feature group.
# 4. (b) Mean absolute SHAP value of the 12 most important features within each segment.
check(fig,'figures_v2/fig2_shap.png'); plt.close(fig)


# ---------------------------------------------------------------------
from figstyle import *
import os, pathlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
def check(fig,path):
    fig.savefig(path, dpi=500)
    dpi=round(Image.open(path).info.get("dpi",(0,))[0],1) or 500; sw=round(Image.open(path).size[0]/dpi,2)
    f=render_check(fig, final_width_in=sw, min_pt=7); print(path, "width", sw, {k:v for k,v in f.items() if v} or "nothing found")
fa=pd.read_csv('analysis_v2/fairness_audit.csv'); mi=pd.read_csv('analysis_v2/fairness_mitigation_heldout.csv'); sw=pd.read_csv('analysis_v2/targeting_sweep.csv')
gn=['Women','Poorest 40%','Rural','Aged 50+','Primary education or less'][::-1]; yy=np.arange(len(gn))
S={'Prospecting model':fa[fa.analysis=='Prospecting model | economies equal'].set_index('group'),
   'Full model':fa[fa.analysis=='Full model | economies equal'].set_index('group'),
   'Without sensitive attributes':fa[fa.analysis=='Prospecting model without sensitive attributes | economies equal'].set_index('group'),
   'Held-out group thresholds':mi[mi.analysis=='Prospecting model | held-out equal-opportunity thresholds'].set_index('group')}
sty={'Prospecting model':('o','#1f5fa8',0.30),'Full model':('o','#8fb3dd',0.10),'Without sensitive attributes':('s','#7a7a7a',-0.10),'Held-out group thresholds':('D','#d08a2c',-0.30)}
apply_figure_style(sizes=(9,8,7))
fig,axs=plt.subplots(1,2,figsize=(6.5,3.9),sharey=True,gridspec_kw=dict(wspace=0.12))
for lab,(mk,c,o) in sty.items():
    d=S[lab].loc[gn]
    axs[0].errorbar(d.sel_ratio,yy+o,xerr=[d.sel_ratio-d.sel_ratio_lo,d.sel_ratio_hi-d.sel_ratio],fmt=mk,color=c,ms=4.5,lw=1,capsize=0,label=lab)
    axs[1].errorbar(100*d.TPR_diff,yy+o,xerr=[100*(d.TPR_diff-d.TPR_diff_lo),100*(d.TPR_diff_hi-d.TPR_diff)],fmt=mk,color=c,ms=4.5,lw=1,capsize=0)
ax=axs[0]; ax.axvspan(0.8,1.15,color='#eeeeee',zorder=0); ax.axvline(1,color='#555555',lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(gn); ax.set_xlim(0,1.15); ax.set_ylim(-0.6,len(gn)-0.4); ax.set_xlabel('Selection ratio (group ÷ rest)')
ax.set_title('Selected less often',loc='left'); ax.text(1.0,-0.5,' four-fifths\n band',fontsize=7,color='#555555',va='bottom'); panel_letter(ax,'a',dx=-0.75)
ax=axs[1]; ax.axvline(0,color='#555555',lw=0.8); ax.set_xlim(-55,5); ax.set_xlabel('Gap in adopters reached (pp)')
ax.set_title('Their adopters missed more',loc='left'); panel_letter(ax,'b',dx=-0.08)
fig.legend(loc='lower center',ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.16),handletextpad=0.3,columnspacing=1.2)
# Methods: figures_v2/fig3_fairness.png
# 1. Out-of-fold LightGBM predictions of digital merchant payment, countries held out, clean 2024 sample, economies weighted equally.
# 2. Targeting rule selects the 30% of adults with the highest predicted probability.
# 3. (a) Selection rate of each group divided by that of the rest; (b) difference in the share of actual adopters selected (true-positive rate), percentage points.
# 4. Prospecting model uses 25 pre-contact features; full model adds 10 contemporaneous financial-behaviour features; grey squares drop gender, age, education, income and rural from the prospecting model.
# 5. Orange diamonds: group-specific thresholds fitted on training countries and applied to held-out countries.
# 6. Bars are 95% intervals from country bootstrap resamples (200; 100 for held-out thresholds).
check(fig,'figures_v2/fig3_fairness.png'); plt.close(fig)
# Figure 4: sweep, prospecting model, TPR gap vs targeting share
p=sw[sw.model=='Prospecting model']; cols={'Women':'#8a8a8a','Poorest 40%':'#1f5fa8','Rural':'#2e9e8f','Aged 50+':'#b5651d','Primary education or less':'#7b3294'}
fig,ax=plt.subplots(figsize=(3.5,2.8))
xs=[];ys=[];labs=[]
for g_,c in cols.items():
    d=p[p.group==g_].sort_values('share'); ax.plot(100*d.share,100*d.TPR_diff,'-o',color=c,ms=3.5,lw=1.4); xs.append(100*d.share.values); ys.append(100*d.TPR_diff.values); labs.append(g_)
ax.axhline(0,color='#555555',lw=0.8); ax.axvline(30,color='#bbbbbb',lw=0.8,ls=':')
end_of_line_labels(ax,xs,ys,['Women','Poorest 40%','Rural','Aged 50+','Primary educ.'],colors=list(cols.values()),fontsize=7)
ax.set_xlabel('Share of adults targeted (%)'); ax.set_ylabel('Gap in adopters reached (pp)'); ax.set_xticks([10,20,30,40,50]); ax.margins(x=0.04)
ax.set_title('Gaps narrow only as targeting widens',loc='left')
# Methods: figures_v2/fig4_sweep.png
# 1. Out-of-fold predictions of the prospecting LightGBM model (countries held out), economies weighted equally.
# 2. For each targeting share, the rule selects that share of adults with the highest predicted probability.
# 3. Lines show the group-minus-rest difference in the share of actual adopters selected; the dotted line marks the 30% rule used in the main audit.
check(fig,'figures_v2/fig4_sweep.png'); plt.close(fig)


# ---------------------------------------------------------------------
from figstyle import *
import os, pathlib
import pandas as pd, matplotlib.pyplot as plt
from PIL import Image
sw=pd.read_csv('analysis_v2/targeting_sweep.csv'); p=sw[sw.model=='Prospecting model']
cols={'Women':'#8a8a8a','Poorest 40%':'#1f5fa8','Rural':'#2e9e8f','Aged 50+':'#b5651d','Primary education or less':'#7b3294'}
apply_figure_style(sizes=(9,8,7))
fig,ax=plt.subplots(figsize=(3.5,3.2))
for g_,c in cols.items():
    d=p[p.group==g_].sort_values('share'); ax.plot(100*d.share,100*d.TPR_diff,'-o',color=c,ms=3.5,lw=1.4,label=g_)
ax.axhline(0,color='#555555',lw=0.8); ax.axvline(30,color='#bbbbbb',lw=0.8,ls=':')
ax.set_xlabel('Share of adults targeted (%)'); ax.set_ylabel('Gap in adopters reached (pp)'); ax.set_xticks([10,20,30,40,50]); ax.margins(x=0.04)
ax.set_title('Gaps shrink as targeting widens',loc='left')
fig.legend(loc='lower center',ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.55,-0.2),handlelength=1.5,columnspacing=1)
# Methods: figures_v2/fig4_sweep.png
# 1. Out-of-fold predictions of the prospecting LightGBM model (countries held out), economies weighted equally.
# 2. For each targeting share, the rule selects that share of adults with the highest predicted probability.
# 3. Lines show the group-minus-rest difference in the share of actual adopters selected; the dotted line marks the 30% rule used in the main audit.
fig.savefig('figures_v2/fig4_sweep.png',dpi=500)
sw_in=round(Image.open('figures_v2/fig4_sweep.png').size[0]/500,2)
f=render_check(fig,final_width_in=sw_in,min_pt=7); print("width",sw_in,{k:v for k,v in f.items() if v} or "nothing found"); plt.close(fig)
