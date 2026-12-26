"""Cross-check stored results against older tables and independent CPU implementation."""
from pathlib import Path
import json,csv
from MCT10.benchmark import metrics,read
root=Path(__file__).resolve().parent
def rows(f):
    return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
d={(x['ID'],x['Method']):x for x in rows('逐图完整指标.csv')}
assert len(d)==420
err={}
def check(k,a,b):
    err.setdefault(k,[]).append(abs(float(a)-float(b)))
whole=dict(PSNR='psnr',RGB_SSIM='ssim',DE00='de00_mean')
for i in [10,11,12]:
    path=f'../../MCT{i}/结果/'
    for x in rows(path+'同口径明细.csv'):
        y=d.get(('N'+x['ID'],x['Method']))
        if y:
            for k,m in whole.items():check(k,x[m],y[k])
    for x in rows(path+'明细.csv'):
        y=d.get((x['ID'],x['Method']))
        if not y or x['Region']=='整体':continue
        pre={'浓雾区':'Dense_', '极浓雾区':'Extreme_'}[x['Region']]
        for k in ['SSIM','HF_cos','HF_RMSE','HF_ratio','Chroma','pixels']:
            check(k,x[{'Chroma':'Chroma_ab','pixels':'Pixels'}.get(k,k)],y[pre+k])
print({k:(len(v),max(v)) for k,v in err.items()})
scenes=json.loads((root/'scenes.json').read_text(encoding='utf-8'))
for s in ['N01','N21','N54','D25']:
    paths=scenes[s]['paths']
    vals=metrics(*[read(root/paths[m]) for m in ['有雾输入','无雾参考','第十二版']])
    for k,m in whole.items():check('CPU_'+k,vals[m],d[s,'第十二版'][k])
    print(s, {k:v[-1] for k,v in err.items() if k.startswith('CPU')})
assert max(map(max,err.values()))<1e-4
