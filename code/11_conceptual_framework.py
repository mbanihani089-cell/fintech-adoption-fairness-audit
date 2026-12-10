"""Conceptual framework diagram (Figure 1 of the paper, black and white)."""
import os
os.makedirs("figures_v2", exist_ok=True)
from figstyle import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
apply_figure_style(sizes=(9,8,7))
fig=plt.figure(figsize=(7.0,4.4)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-1,105); ax.set_ylim(-1,66); ax.axis('off')
K='#000000'; G='#555555'
def box(x,y,w,h,title,body,fc='white',lw=0.9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.5",fc=fc,ec=K,lw=lw))
    ax.text(x+w/2,y+h-2,title,ha='center',va='top',fontsize=8,fontweight='bold',color=K)
    ax.text(x+w/2,y+h-6.6,body,ha='center',va='top',fontsize=7,linespacing=1.3,color=K)
def line(p,q,col=K,ls='-',head=True,lw=1.0,rad=0):
    ax.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='-|>' if head else '-',lw=lw,color=col,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=9,connectionstyle=f"arc3,rad={rad}"))
def lab(x,y,t):
    ax.text(x,y,t,fontsize=7,ha='center',va='center',color=K,fontweight='bold',bbox=dict(boxstyle='round,pad=0.15',fc='white',ec='none'))
box(0,42,25,16,'Demographics','Gender, age, education,\nincome, rural residence')
box(0,21,25,16,'Access and connectivity','Bank account, mobile money,\nphone, smartphone, internet')
box(0,0,25,16,'Country conditions','Income, credit, branches,\nATMs, internet, governance')
box(37,42,26,16,'Consumer segments','RQ1: five segments formed\nfrom access and behaviour,\nprofiled by demographics')
box(37,19,26,17,'Prediction and SHAP','RQ2: LightGBM with countries\nheld out; SHAP explains\nwhich inputs drive it')
box(37,0,26,13,'Remedies','RQ4: drop sensitive inputs;\ngroup thresholds')
box(75,42,25,16,'Digital merchant\npayment','\nOutcome: paid a shop or\nonline seller digitally')
box(75,19,25,17,'Targeting and fairness','RQ3: top 30% selected;\nselection ratio and gap\nin adopters reached',lw=1.6)
for y in (50,29,8): line((25,y),(30,y),head=False)
line((30,8),(30,50),head=False)
line((30,27.5),(37,27.5),lw=1.6); lab(33.5,30.2,'H1')
line((30,50),(37,50))
line((50,42),(50,36))
line((63,32),(75,46)); lab(68.6,42.2,'predicts')
line((87.5,42),(87.5,36))
line((63,25),(75,25),lw=1.6); lab(69,27.6,'H2, H3')
line((63,7),(87.5,19),lw=1.6,rad=0.25); lab(80,8.8,'H4, H5')
line((12.5,42),(12.5,37),col=G,ls='--'); ax.text(14,39.5,'proxy',fontsize=7,color=G,style='italic',va='center')
line((12.5,58),(12.5,62.5),col=G,ls='--',head=False); line((12.5,62.5),(103,62.5),col=G,ls='--',head=False)
line((103,62.5),(103,28),col=G,ls='--',head=False); line((103,28),(100.3,28),col=G,ls='--')
ax.text(55,64.3,'Audited groups: women, poorest 40%, rural, aged 50+, primary education or less',fontsize=7,ha='center',va='center',color=G,style='italic')
# Methods: figures_v2/fig0_framework.png
# 1. Conceptual diagram of the study, drawn from its research questions and hypotheses; it shows no data.
# 2. Black and white: boxes are constructs; solid arrows are relations the analysis estimates, thick arrows carry hypotheses; dashed grey lines show that demographics define the audited groups and act through access.
# 3. Labels H1 to H5 place each hypothesis on the relation it tests.
fig.savefig('figures_v2/fig0_framework.png',dpi=500)
sw=round(Image.open('figures_v2/fig0_framework.png').size[0]/500,2)
f=render_check(fig,final_width_in=sw,min_pt=7); print('width',sw,{k:v for k,v in f.items() if v} or 'nothing found'); plt.close(fig)