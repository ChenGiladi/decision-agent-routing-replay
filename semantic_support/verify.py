"""Recompute exploratory paired support and full-capacity semantic contrasts with NumPy."""
from pathlib import Path
import csv,json
import numpy as np
p=Path(__file__).resolve().parent
params=json.loads((p/'resampling.json').read_text())
def rows(n):
 with (p/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
fixed=rows('fixed_worlds.csv')
assert len({r['world'] for r in fixed})==len(fixed)==512
gold=np.array([int(r['gold_connected']) for r in fixed]);R=params['replicates']
def pct_ci(rep):return np.quantile(100*rep,[.025,.975]).tolist()
def pair(a,b):
 d=a-b;rng=np.random.default_rng(params['fixed_seed']);boot=np.zeros(R)
 for target in (0,1):
  v=d[gold==target];assert len(v)==256
  boot+=v[rng.integers(0,len(v),(R,len(v)))].mean(axis=1)/2
 return {'first':int(a.sum()),'second':int(b.sum()),'first_only':int(((a==1)&(b==0)).sum()),'second_only':int(((a==0)&(b==1)).sum()),'both':int((a*b).sum()),'neither':int(((1-a)*(1-b)).sum()),'pp':float(100*d.mean()),'CI95_pp':pct_ci(boot)}
out={}
for metric in ['supported','correct_b64']:
 for baseline in ['linear','logistic']:
  a,b=(np.array([int(r[metric+'_'+k]) for r in fixed]) for k in ['clm',baseline])
  out[metric+'_clm_minus_'+baseline]=pair(a,b)
training=rows('paired_training.csv')
worlds=[r['world'] for r in fixed]
lookup={(r['world'],int(r['seed'])):r for r in training}
seeds=sorted({int(r['seed']) for r in training})
assert len(seeds)==10 and len(lookup)==len(training)==5120
counts=[];diffs=[]
for s in seeds:
 a,b=(np.array([int(lookup[(w,s)]['supported_'+k]) for w in worlds]) for k in ('clm','linear'))
 counts.append([s,int(a.sum()),int(b.sum())]);diffs.append(a-b)
d=np.array(diffs);rng=np.random.default_rng(params['training_seed'])
seed_indices=rng.integers(0,len(seeds),(R,len(seeds)));sboot=d.mean(axis=1)[seed_indices].mean(axis=1)
rng=np.random.default_rng(params['training_seed']+1)
cross=np.empty(R)
strata=[np.where(gold==x)[0] for x in (0,1)]
for i in range(0,R,100):
 n=min(100,R-i);selected_seeds=rng.integers(0,10,(n,10));selected_worlds=np.concatenate([rng.choice(ix,(n,len(ix)),replace=True) for ix in strata],axis=1)
 cross[i:i+n]=d[selected_seeds[:,:,None],selected_worlds[:,None,:]].mean(axis=(1,2))
out['supported_repeated_training']={'counts_seed_clm_linear':counts,'mean_clm':float(np.mean([v[1] for v in counts])),'mean_linear':float(np.mean([v[2] for v in counts])),'difference_pp':100*float(d.mean()),'seed_conditional_ci95_pp':pct_ci(sboot),'crossed_ci95_pp':pct_ci(cross)}
value=json.dumps(out,indent=2)+'\n'
expected=p/'estimates.json'
if expected.is_file():assert json.loads(expected.read_text())==out
print(value,end='')
