"""Merge WDI/WGI country indicators, drop economies and incomplete respondents.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
if 'em' not in globals(): em = pd.read_csv('findex/findex_emerging_2021_2024.csv', low_memory=False)
def ws(d,c):
    x=pd.to_numeric(d[c],errors='coerce'); m=x.notna(); return round(100*np.average(x[m]==1,weights=d.loc[m,'wgt']),1)
for y in (2021,2024):
    d=em[em.year==y]
    print(y, {c:ws(d,c) for c in ['account','account_mob','anydigpayment','merchantpay_dig','female','rural','poor40']},
          "rural missing %", round(100*pd.to_numeric(d.rural,errors='coerce').isna().mean(),1))
print("fin2 values 2024:", pd.to_numeric(em[em.year==2024].fin2,errors='coerce').value_counts(dropna=False).to_dict())


# ---------------------------------------------------------------------
cc = pd.read_csv("data/country_controls_2019_2024.csv")
short = {"NY.GDP.PCAP.PP.KD":"gdppc_ppp","NY.GDP.MKTP.KD.ZG":"gdp_growth","FP.CPI.TOTL.ZG":"inflation","IT.NET.USER.ZS":"internet_users_pct",
 "IT.CEL.SETS.P2":"mobile_subs_per100","FS.AST.PRVT.GD.ZS":"private_credit_gdp","FB.CBK.BRCH.P5":"bank_branches_per100k","FB.ATM.TOTL.P5":"atms_per100k",
 "SP.URB.TOTL.IN.ZS":"urban_pop_pct","SL.TLF.CACT.FE.ZS":"female_lfp","GOV_WGI_RQ.EST":"wgi_regulatory_quality","GOV_WGI_RL.EST":"wgi_rule_of_law",
 "GOV_WGI_GE.EST":"wgi_gov_effectiveness","GOV_WGI_CC.EST":"wgi_control_corruption"}
cc = cc[cc.value.notna()].copy(); cc['var']=cc.indicator_code.map(short)
codes = em.economycode.unique()
rows=[]; src=[]
for wave, prefs in {2021:[2021,2020,2019], 2024:[2024,2023,2022]}.items():
    for iso in codes:
        r={'economycode':iso,'year':wave}
        for v in short.values():
            s=cc[(cc.iso3==iso)&(cc['var']==v)]
            for y in prefs:
                hit=s[s.year==y]
                if len(hit): r[v]=float(hit.value.iloc[0]); src.append((wave,v,y)); break
        rows.append(r)
ctrl=pd.DataFrame(rows)
ctrl['log_gdppc_ppp']=np.log(ctrl.gdppc_ppp)
present = ctrl.merge(em[['economycode','year']].drop_duplicates(), on=['economycode','year'])
cov = present.drop(columns=['economycode','year']).notna().mean().mul(100).round(1)
print("country-wave coverage %:\n", cov.to_string())
s=pd.DataFrame(src,columns=['wave','var','yr']); print(s.groupby(['wave','yr']).size())
miss = present[present.drop(columns=['economycode','year']).isna().any(axis=1)]
print("country-waves with any gap:", len(miss)); print(miss.set_index(['economycode','year']).isna().sum(axis=1).sort_values(ascending=False).head(15).to_dict())
present.to_csv('findex/country_controls_by_wave.csv', index=False)
emc = em.merge(present, on=['economycode','year'], how='left')
emc.to_csv('findex/findex_emerging_2021_2024_with_controls.csv', index=False)
print(emc.shape)


# ---------------------------------------------------------------------
import numpy as np, pandas as pd
present = pd.read_csv('findex/country_controls_by_wave.csv')
emc = pd.read_csv('findex/findex_emerging_2021_2024_with_controls.csv', low_memory=False)
ctrl_cols=[c for c in present.columns if c not in ('economycode','year','log_gdppc_ppp')]
gap = present.set_index(['economycode','year'])[ctrl_cols].isna().sum(axis=1).unstack('year')
gap = gap[(gap.fillna(0)>0).any(axis=1)]
names = emc.drop_duplicates('economycode').set_index('economycode').economy
gap.insert(0,'economy',names.reindex(gap.index))
print(gap.sort_values([2021,2024],ascending=False).to_string())
drop = gap[(gap[[2021,2024]].fillna(0)>=3).any(axis=1)].index.tolist()
print("\nDropping (3+ of 14 indicators missing in a wave):", [(c,names[c]) for c in drop])
emd = emc[~emc.economycode.isin(drop)].copy()
print(emd.groupby('year').agg(respondents=('wgt','size'), economies=('economycode','nunique')))
print("in both waves:", len(set(emd[emd.year==2021].economycode)&set(emd[emd.year==2024].economycode)))
left = emd.drop_duplicates(['economycode','year'])[ctrl_cols].isna().sum()
print("remaining country-waves with a missing value per indicator:\n", left[left>0].to_string())
emd.to_csv('findex/findex_analysis_sample.csv', index=False)
pd.DataFrame({'economycode':drop,'economy':[names[c] for c in drop]}).to_csv('findex/dropped_economies.csv',index=False)


# ---------------------------------------------------------------------
if 'present' not in globals():
    import numpy as np, pandas as pd
    present = pd.read_csv('findex/country_controls_by_wave.csv')
    drop = pd.read_csv('findex/dropped_economies.csv').economycode.tolist()
ctrl_cols=[c for c in present.columns if c not in ('economycode','year','log_gdppc_ppp')]
p = present[~present.economycode.isin(drop)].copy()
p['full'] = p[ctrl_cols].notna().all(axis=1)
by = p.pivot(index='economycode', columns='year', values='full')
print("countries in sample:", len(by))
print("full in 2024 wave:", int(by[2024].fillna(False).sum()), "of", int(by[2024].notna().sum()))
print("full in 2021 wave:", int(by[2021].fillna(False).sum()), "of", int(by[2021].notna().sum()))
both = by[(by[2021]==True)&(by[2024]==True)]
print("full in BOTH waves:", len(both))
print("not full:", p[~p.full][['economycode','year']].assign(missing=p[~p.full][ctrl_cols].isna().apply(lambda r: ', '.join(r.index[r]), axis=1)).to_string(index=False))


# ---------------------------------------------------------------------
import numpy as np, pandas as pd, os
dic = pd.read_csv('findex/variable_dictionary.csv')
d = pd.read_csv('findex/findex_analysis_sample.csv', low_memory=False)
d24 = d[d.year==2024].copy()
cand = ['account_fin','account_mob','saved','borrowed','receive_wages','receive_transfers','receive_pensions','receive_agriculture','pay_utilities','domestic_remittances','dig_account','fin2','fin3','con1','con9','con24','con12','con30c','con30f','fin46','fin50','con21','merchantpay_dig','anydigpayment']
for c in cand:
    x = pd.to_numeric(d24[c], errors='coerce')
    row = dic[dic.variable==c]
    print(f"{c:22s} miss={x.isna().mean():.2f} vals={dict(x.value_counts().sort_index().head(6))} | {row.label.values[0][:55] if len(row) else ''} | {row.coding.values[0][:90] if len(row) else ''}")
