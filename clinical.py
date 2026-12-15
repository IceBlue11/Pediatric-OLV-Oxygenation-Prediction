"""Clinical summaries from the English P8 workbook."""
from pathlib import Path
import argparse, math, hashlib
import pandas as pd
import numpy as np
from p8_input import DEFAULT_P8, read_p8

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input', type=Path, default=DEFAULT_P8)
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results')
args = parser.parse_args()
src, out = args.input, args.output
x = read_p8(src)
out.mkdir(exist_ok=True, parents=True)
x.index = x.id
x.columns = range(83)
a = x[x[71]=='Included']
missing = x[x[68].isna()]
b = missing.loc[missing[81]=='Eligible']
assert (len(a),len(missing),len(b))==(181,29,26)
assert missing[72].isna().all() and missing[82].isna().all()
assert np.allclose(a[80]*100/a[72],a[82]) and (a[68]==(a[82]<=300)).all()
assert np.allclose(a[75]-a[73],a[74],equal_nan=True)
assert (a[[69,70]]>0).all().all()
def arr(g,j):return g[j].dropna().to_numpy(float)
def fmt(z):return f'{z:.2f}'.rstrip('0').rstrip('.')
def desc(t,j):
 if not len(t):return 'NA'
 if j in (2,5):return f'{int(t.sum())}/{len(t)} ({100*t.mean():.1f}%)'
 if len(t)<5:return 'n<5'
 q,l,h=np.percentile(t,[50,25,75])
 return f'{fmt(q)} [{fmt(l)}, {fmt(h)}]'
def save(name,title,head,lines,note):
 tab=[' | '.join(map(str,row)) for row in [head,['---']*len(head),*lines]]
 (out/name).write_text('# '+title+'\n\n'+'\n'.join(tab)+'\n\n'+note+'\n',encoding='utf-8-sig')
rng=np.random.default_rng(20261215)
def ranktest(t,u):
 # Mann-Whitney U, two-sided normal approximation with ties and continuity correction
 n,m=len(t),len(u); N=n+m
 z=np.r_[t,u]; _,cnt=np.unique(z,return_counts=True)
 U=pd.Series(z).rank()[:n].sum()-n*(n+1)/2
 assert U==np.sum(t[:,None]>u)+0.5*np.sum(t[:,None]==u)
 v=n*m/12*(N+1-np.sum(cnt**3-cnt)/(N*(N-1)))
 return math.erfc(max(0,abs(U-n*m/2)-.5)/math.sqrt(2*v))
def boot(t):return np.median(rng.choice(t,(20000,len(t))),axis=1)
lines=[]
def durations():
 mask=a[82]<=300
 assert mask.sum()==52 and (~mask).sum()==129
 j1,j0=a[mask],a[~mask]
 for j,lab in [(70,'Invasive ventilation'),(69,'ICU stay')]:
  t,u=arr(j1,j),arr(j0,j)
  lo,hi=np.percentile(boot(t)-boot(u),[2.5,97.5])
  lines.append(['≤300',lab,len(t),desc(t,j),len(u),desc(u,j),f'{fmt(np.median(t)-np.median(u))} [{fmt(lo)}, {fmt(hi)}]',f'{ranktest(t,u):.4f}'])
durations()
save('Q1.md','Clinical outcomes by recalculated P/F (mmHg)', ['Definition','Duration (min)','N impaired','Impaired','N other','Other','Median difference [95% CI]','P'],lines,'Median [Q1, Q3]. Difference = impaired minus other; independent within-group patient bootstrap (20,000 replicates, percentile interval, seed 20261215). Two-sided Mann–Whitney tests compare distributions, not specifically medians. Exploratory, unadjusted, no multiplicity correction.')
groups=[a,a[a[68]==1],a[a[68]==0]]
lines=[]
for j,label in enumerate(['FiO₂ (%)','PEEP (cmH₂O)','Set pressure difference (cmH₂O)','Set inspiratory airway pressure (cmH₂O)','PIP (cmH₂O)','Tidal volume (mL)','Respiratory rate (/min)','Inspiratory time (s)','PaO₂ (mmHg)'],72):
 vals=[arr(g,j) for g in groups]
 lines.append([label,*[f'{desc(t,j)}; n={len(t)}' for t in vals],f'{min(vals[0]):g}–{max(vals[0]):g}'])
save('Q2.md','Thirty minutes after restoration of two-lung ventilation',['Parameter','All (181)','P/F ≤300 (52)','P/F >300 (129)','Overall range'],lines,'Median [Q1, Q3] among available observations. Set pressure difference = set inspiratory airway pressure minus set PEEP. No static plateau pressure was obtained by occlusion; total PEEP was not systematically measured. Missing pressures were not assigned zero. The time label does not establish exact synchronization or identical ventilator settings. No recruitment history is supplied.')
lines=[]
for j,lab in [(1,'Age (months)'),(2,'Male'),(3,'Weight (kg)'),(4,'Height (cm)'),(5,'Left-sided surgery'),(6,'Anesthesia duration (min)'),(7,'Surgical duration (min)'),(59,'Preoperative neutrophils'),(61,'Preoperative CRP'),(17,'Heart rate (/min)'),(19,'PIP (cmH₂O)'),(21,'Tidal volume (mL)'),(23,'Respiratory rate (/min)'),(25,'PEEP (cmH₂O)'),(27,'Set inspiratory airway pressure (cmH₂O)'),(33,'Ti/Ttot'),(35,'Set pressure difference (cmH₂O)'),(43,'FiO₂ (%)'),(49,'PaCO₂ (mmHg)'),(51,'P/F (mmHg)'),(55,'Blood base excess (mmol/L)'),(70,'Invasive ventilation (min)'),(69,'ICU stay (min)')]:
 t,u=arr(a,j),arr(b,j)
 smd='NA'
 if min(len(t),len(u))>=5:
  def var(z):return z.var(ddof=0 if j in (2,5) else 1)
  sd=math.sqrt((var(t)+var(u))/2)
  if sd:smd=f'{abs(t.mean()-u.mean())/sd:.3f}'
 lines.append([lab,len(t),desc(t,j),len(u),desc(u,j),smd])
save('Q4.md','Characteristics by outcome availability',['Variable','n/181','Included','n/26','Missing outcome','Absolute SMD'],lines,'Available observations; continuous variables: median [Q1, Q3]; binary: n/N (%). Heart rate through blood base excess refer to 30 min after OLV initiation. The final two rows describe recovery, not baseline characteristics. Absolute standardized mean difference = absolute difference of means divided by the square root of the average sample variance (binary: use p[1−p]). Summaries and SMD suppressed if n<5 in that group. No imputation. Counts of available values are essential for interpretation.')
print('Set pressure above PIP:',(a[75]>a[76]).sum(),'missing group PaO2:',b[80].count())
print('Infants <12 mo:',(a[1]<12).sum(),'boundary:',(a[82]==300).sum())
print(src.name,hashlib.sha256(src.read_bytes()).hexdigest())
a=a.copy()
a['vt']=a[21]/a[3]
# Original submitted Table 1 aggregates, not estimated from supplemental data.
original_table={'asa': ['179 (98.9%)', '52 (100.0%)', '127 (98.4%)'], 'olv': ['125 [89, 165]', '120 [90, 145]', '126 [88, 170]']}
groups=[a,a[a[68]==1],a[a[68]==0]]
def freq(z):return f'{z.sum()} ({100*z.mean():.1f}%)'
def summary(g,j):
 z=g[j].dropna()
 if j in (2,5):return freq(z)

 return desc(arr(g,j),j)
table=[]
for j in [1,2,3,'asa',5,'olv',6,7,58,59,60,61,'vt',43,23,35,25,33,49,55,17]:
 if j in original_table:
  table.append([j,*original_table[j],*([0]*3 if j=="asa" else ["NR"]*3)])
  continue
 table.append([str(j),*[summary(g,j) for g in groups],*[int(g[j].isna().sum()) for g in groups]])
for q in sorted(a[25].dropna().unique()):
 table.append([f'PEEP{int(q)}',*[freq(g[25].dropna()==q) for g in groups],0,0,0])
pd.DataFrame(table,columns=['P8_zero_based','Overall','Event','Other','Missing','MissingEvent','MissingOther']).to_csv(out/'table1.csv',index=False)
p=len(groups[1])/len(a);rmax=1-math.exp(2*(p*math.log(p)+(1-p)*math.log(1-p)))
samples=[]
for r2 in [.05,.10,.15]:
 ns=[math.ceil(10/((h-1)*math.log(1-r2/h))) for h in [.9,r2/(r2+.05*rmax)]]
 ns.append(math.ceil(1.96**2*p*(1-p)/.05**2))
 samples.append([r2,*ns,max(ns)])
pd.DataFrame(samples,columns=['R2','Shrinkage','Optimism','Precision','Minimum']).to_csv(out/'sample_size.csv',index=False)
