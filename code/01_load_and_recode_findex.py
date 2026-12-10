"""Load Global Findex 2025 and 2021 microdata, keep emerging economies, recode variables.

Run through run_all.py, which executes the scripts in order in one Python session
(later steps use objects created by earlier ones)."""
import os
ROOT = os.environ.get("REPLICATION_ROOT", ".")


# ---------------------------------------------------------------------
import os, zipfile, glob, pandas as pd
src = "raw/WLD_2024_FINDEX_v02_M_STATA14.zip"
dst = os.path.join(ROOT, ".cache", "findex2025")
os.makedirs(dst, exist_ok=True)
with zipfile.ZipFile(src) as z:
    print(z.namelist())
    z.extractall(dst)
dta = [f for f in glob.glob(dst+"/**/*.dta", recursive=True)]
print(dta)
rdr = pd.io.stata.StataReader(dta[0])
vlab = rdr.variable_labels()
df = pd.read_stata(dta[0], convert_categoricals=False)
print(df.shape, "economies:", df['economy'].nunique())
pd.set_option('display.width', 250, 'display.max_rows', 300)
for c in df.columns:
    print(f"{c:28s} {vlab.get(c,'')[:80]:80s} nonmiss={df[c].notna().mean():.2f}")


# ---------------------------------------------------------------------
import numpy as np
cols=list(df.columns)
print("middle vars:", ", ".join(cols[19:120]))
vl = rdr.value_labels()
lblmap = rdr._lbllist if hasattr(rdr,'_lbllist') else None
for c in ['female','educ','inc_q','emp_in','urbanicity','regionwb','merchantpay_dig','fin15']:
    print(c, df[c].value_counts(dropna=False).sort_index().to_dict())
print(df.groupby('regionwb')['economy'].nunique())
def w(c, sub=None):
    d = df if sub is None else df[sub]
    m = d[c].notna()
    return np.average(d.loc[m,c]==1, weights=d.loc[m,'wgt'])
for c in ['account','account_mob','dig_account','merchantpay_dig']:
    if c in df: print(c, "obs", df[c].notna().sum())


# ---------------------------------------------------------------------
lab = pd.read_stata(dta[0], columns=['female','educ','inc_q','emp_in','urbanicity','anydigpayment','merchantpay_dig'], convert_categoricals=True)
for c in lab.columns: print(c, lab[c].value_counts(dropna=False).to_dict())
em = df[df.regionwb!='High income']
print("Emerging sample:", em.shape[0], "respondents,", em.economy.nunique(), "economies")
print(sorted(em.economy.unique()))
for c in ['account','account_mob','dig_account','anydigpayment','merchantpay_dig']:
    m=em[c].notna(); print(c, "n=",m.sum(), "weighted share=", round(np.average(em.loc[m,c]==1, weights=em.loc[m,'wgt']),3))


# ---------------------------------------------------------------------
import os, zipfile, glob, numpy as np, pandas as pd
W=ROOT
up="raw/"
d21=os.path.join(W,".cache","findex2021"); os.makedirs(d21,exist_ok=True)
with zipfile.ZipFile(up+"WLD_2021_FINDEX_v03_M_Stata.zip") as z: print(z.namelist()); z.extractall(d21)
f21=glob.glob(d21+"/**/*.dta",recursive=True)[0]
if 'df' not in globals():
    f25=glob.glob(os.path.join(W,".cache","findex2025","**","*.dta"),recursive=True)[0]
    df=pd.read_stata(f25,convert_categoricals=False)
r21=pd.io.stata.StataReader(f21); v21=r21.variable_labels()
d21f=pd.read_stata(f21,convert_categoricals=False)
print("2021:",d21f.shape,"economies",d21f.economy.nunique())
common=[c for c in d21f.columns if c in df.columns]
print("common vars:",len(common)); print(", ".join(common))
key=['female','age','educ','inc_q','emp_in','urbanicity','urbanicity_f2f','regionwb','account','account_fin','account_mob','dig_account','anydigpayment','merchantpay_dig','borrowed','saved','receive_wages','receive_transfers','pay_utilities','domestic_remittances','wgt']
for k in key: print(f"{k:22s} 2021:{'Y' if k in d21f else '-'}  2025:{'Y' if k in df else '-'}  {v21.get(k,'')[:60]}")
print(d21f.regionwb.value_counts().to_dict() if d21f.regionwb.dtype==object else d21f.regionwb.value_counts().to_dict())


# ---------------------------------------------------------------------
def emerging(d): return d[(d.regionwb!='High income')&(d.regionwb!='')]
e21, e25 = emerging(d21f), emerging(df)
s21, s25 = set(e21.economy), set(e25.economy)
both = s21 & s25
print("Emerging economies: 2021", len(s21), "| 2024", len(s25), "| in both", len(both))
print("Only 2021:", sorted(s21-s25)); print("Only 2024:", sorted(s25-s21))
def ws(d,c):
    m=d[c].notna(); return round(100*np.average(d.loc[m,c]==1,weights=d.loc[m,'wgt']),1)
b21, b25 = e21[e21.economy.isin(both)], e25[e25.economy.isin(both)]
print("Respondents in common economies: 2021", len(b21), "| 2024", len(b25))
for c in ['account','account_mob','anydigpayment','merchantpay_dig']:
    print(f"{c:16s} 2021 {ws(b21,c):5.1f}%   2024 {ws(b25,c):5.1f}%")
print("female codes 2021", d21f.female.value_counts().to_dict(), "| urbanicity_f2f", d21f.urbanicity_f2f.value_counts(dropna=False).to_dict())


# ---------------------------------------------------------------------
import os,glob
f25=glob.glob(os.path.join(W,".cache","findex2025","**","*.dta"),recursive=True)[0]
r25=pd.io.stata.StataReader(f25); v25=r25.variable_labels()
lab25=pd.read_stata(f25,convert_categoricals=True); lab21=pd.read_stata(f21,convert_categoricals=True)
for c in ['emp_in','educ','account','account_mob','anydigpayment','fin2','fin14a','con21','con24','fin46']:
    for nm,(L,N) in {'25':(lab25,df),'21':(lab21,d21f)}.items():
        if c in N: print(nm,c, dict(zip(N[c].value_counts(dropna=False).sort_index().index, [L[c][N[c]==k].iloc[0] if (N[c]==k).any() else None for k in N[c].value_counts(dropna=False).sort_index().index])))
print("economycode dtype", df.economycode.dtype, d21f.economycode.dtype)
print(df.economycode.head(3).tolist(), d21f.economycode.head(3).tolist())
# max code per variable in 2025 to find 3/4 DK/Ref
maxv={c:df[c].max() for c in df.columns if df[c].dtype!=object}
print({k:v for k,v in maxv.items() if v in (3,4,5,6,7,8,9,98,99)} )


# ---------------------------------------------------------------------
import re
def clean_wave(path, year):
    rd = pd.io.stata.StataReader(path)
    vlab = rd.variable_labels()
    raw = pd.read_stata(path, convert_categoricals=False)
    # value labels per variable
    rd2 = pd.io.stata.StataReader(path); rd2.read(); lblnames = dict(zip(rd2._varlist, rd2._lbllist)); vals = rd2.value_labels()
    out = raw.copy()
    dkpat = re.compile(r"don'?t know|refus|\(dk\)|\(rf\)|\(ref\)|^dk$|^rf$", re.I)
    coding = {}
    for c in raw.columns:
        ln = lblnames.get(c, '')
        if not ln or ln not in vals: continue
        lab = vals[ln]
        miss = [k for k,v in lab.items() if dkpat.search(str(v)) and 'no/dk' not in str(v).lower()]
        if miss: out.loc[out[c].isin(miss), c] = np.nan
        names = {k:str(v).strip().lower() for k,v in lab.items() if k not in miss}
        if set(names.values()) == {'yes','no'}:
            yes = [k for k,v in names.items() if v=='yes'][0]
            out[c] = np.where(out[c].isna(), np.nan, (out[c]==yes).astype(float))
            coding[c] = '1=Yes, 0=No (DK/refused = missing)'
        elif miss:
            coding[c] = 'original codes; DK/refused set to missing: ' + '; '.join(f"{k}={v}" for k,v in lab.items() if k not in miss)
        else:
            coding[c] = '; '.join(f"{k}={v}" for k,v in lab.items())
    rural_src = 'urbanicity' if 'urbanicity' in raw else 'urbanicity_f2f'
    rl = vals[lblnames[rural_src]]
    rural_code = [k for k,v in rl.items() if 'rural' in str(v).lower()][0]
    out['year'] = year
    out['female'] = np.where(raw.female.isna(), np.nan, (raw.female==1).astype(float))
    out['rural'] = np.where(raw[rural_src].isna(), np.nan, (raw[rural_src]==rural_code).astype(float))
    out['in_workforce'] = np.where(raw.emp_in.isna(), np.nan, (raw.emp_in==1).astype(float))
    out['poor40'] = np.where(raw.inc_q.isna(), np.nan, (raw.inc_q<=2).astype(float))
    out['age'] = out['age'].where(out['age'].between(15,99))
    out['age_group'] = pd.cut(out['age'], [14,24,34,44,54,64,120], labels=['15-24','25-34','35-44','45-54','55-64','65+']).astype(str).replace('nan',np.nan)
    out = out.drop(columns=[c for c in ['urbanicity','urbanicity_f2f'] if c in out])
    for c,t in [('female','1=Female, 0=Male'),('rural','1=Rural, 0=Urban (2021: face-to-face interviews only)'),('in_workforce','1=In workforce, 0=Out'),('poor40','1=Poorest 40% (income quintile 1-2) within economy'),('age_group','age bands from age'),('year','survey wave (2021 or 2024 fieldwork)')]:
        coding[c]=t
    vlab.update({'rural':'Respondent lives in rural area','in_workforce':'Respondent is in workforce','poor40':'Poorest 40% of households within economy','age_group':'Age band','year':'Survey wave'})
    return out, vlab, coding, rural_code, rl

c21, l21, k21, rc21, rl21 = clean_wave(f21, 2021)
c25, l25, k25, rc25, rl25 = clean_wave(f25, 2024)
print("rural label 2021:", rl21, "->", rc21, "| 2024:", rl25, "->", rc25)
# harmonize names via code, use 2024 names
name25 = dict(zip(c25.economycode, c25.economy)); c21['economy'] = c21.economycode.map(name25).fillna(c21.economy)
both = pd.concat([c21, c25], ignore_index=True, sort=False)
both['regionwb'] = both.regionwb.replace('', np.nan)
both['regionwb'] = both.regionwb.fillna(both.groupby('economycode').regionwb.transform('first'))
em = both[both.regionwb.notna() & (both.regionwb!='High income')].copy()
front = ['year','economy','economycode','regionwb','wpid_random','wgt','pop_adult','female','age','age_group','educ','inc_q','poor40','in_workforce','rural']
em = em[front + [c for c in em.columns if c not in front]]
print(em.groupby('year').agg(respondents=('wgt','size'), economies=('economycode','nunique')))
print("in both waves:", len(set(em[em.year==2021].economycode)&set(em[em.year==2024].economycode)))
print("unassigned region rows dropped:", both.regionwb.isna().sum())
os.makedirs('findex', exist_ok=True)
em.to_csv('findex/findex_emerging_2021_2024.csv', index=False)
allv = list(em.columns)
dic = pd.DataFrame({'variable':allv,
    'label':[l25.get(v) or l21.get(v,'') for v in allv],
    'in_2021':[v in c21.columns for v in allv], 'in_2024':[v in c25.columns for v in allv],
    'coding':[k25.get(v) or k21.get(v,'') for v in allv]})
dic.to_csv('findex/variable_dictionary.csv', index=False)
print(em.shape, "dictionary rows", len(dic))
