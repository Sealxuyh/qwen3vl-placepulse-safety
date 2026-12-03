"""Order-bias decomposition of the fine-tuning gain. Usage: python analysis/order_bias.py RESULTS_DIR (containing baseline/test and finetune/ft_s{1,2,3}_test)."""
import os, sys
os.chdir(sys.argv[1])
import pandas as pd, numpy as np
b=pd.read_csv('baseline/test/predictions.csv').set_index('pair_id')
fs=[pd.read_csv(f'finetune/ft_s{i}_test/predictions.csv').set_index('pair_id').loc[b.index] for i in (1,2,3)]
y=(b.label=='A')
def deb(d): return ((d.p_A+(1-d.p_A_swapped))/2>=0.5)==y
print('acc base',b.correct.mean(),'ft',[f.correct.mean() for f in fs])
print('order-averaged base',deb(b).mean(),'ft',[deb(f).mean() for f in fs])
allc=np.all([f.correct==1 for f in fs],0); allw=np.all([f.correct==0 for f in fs],0)
fixed=(b.correct==0)&allc; broken=(b.correct==1)&allw
print('fixed',fixed.sum(),'broken',broken.sum())
for name,m in [('fixed',fixed),('broken',broken)]:
    s=b[m]
    print(name,'base predA',(s.pred=='A').mean(),'base inconsistent',(s.consistent==0).mean(),'label A',(s.label=='A').mean())
# baseline errors: share predicting A
e=b[b.correct==0]; print('base errors predA',(e.pred=='A').mean(), 'n',len(e))
for i,f in enumerate(fs):
    e=f[f.correct==0]; print('ft',i+1,'errors predA',(e.pred=='A').mean(),'n',len(e))
# fixed among baseline-inconsistent vs consistent
inc=b.consistent==0
print('fixed from inconsistent',(fixed&inc).sum(),'from consistent',(fixed&~inc).sum())
print('broken from inconsistent',(broken&inc).sum(),'from consistent',(broken&~inc).sum())
