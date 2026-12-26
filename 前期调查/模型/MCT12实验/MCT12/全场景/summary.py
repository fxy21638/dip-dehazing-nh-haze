"""Aggregate equal-scene scores. Do not insert zeros for missing masks."""
import csv,json
from statistics import mean,median
from .measure import ROOT,IDS,METHODS,GROUPS,group,write
def records():
    if not all((ROOT/'records'/(s+'.json')).exists() for s in IDS):
        db={s:{} for s in IDS}
        with (ROOT/'逐图完整指标.csv').open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                for k in list(row)[3:]:
                    row[k]=(int(row[k]) if k.endswith('_pixels') else float(row[k])) if row[k] else None
                db[row['ID']][row['Method']]=row
        assert all(set(r)==set(METHODS) for r in db.values())
        return db
    return {s:{r["Method"]:r for r in json.loads((ROOT/'records'/(s+'.json')).read_text(encoding='utf8'))} for s in IDS}
def groups():
    return {**{g:[s for s in IDS if group(s)==g] for g in GROUPS},
        'NH全部':[s for s in IDS if s[0]=='N'],'其他58张':[s for s in IDS if s not in ('N52','N55')],'留出其余8张':[s for s in IDS if group(s) in GROUPS[:2] and s not in ('N52','N55')],'全部场景':IDS}
def run():
    db=records()
    keys=list(db['N01'][METHODS[0]])[3:]
    summaries=[]
    delta=[]
    stat=[]
    axes=['PSNR','RGB_SSIM','DE00','Extreme_SSIM','Extreme_HF_RMSE','Extreme_HF_cos','Extreme_HF_ratio','Extreme_Chroma']
    for g,ids in groups().items():
        for m in METHODS:
            row=dict(Group=g,Method=m,Images=len(ids),WithExtreme=sum(db[s][m]['Extreme_pixels']>0 for s in ids))
            for k in keys:
                v=[db[s][m][k] for s in ids if db[s][m][k] is not None]
                row[k]=mean(v) if v else None
            summaries.append(row)
        for older,newer in [('有雾输入','第十二版'),('第十版','第十二版'),('第十一版','第十二版'),('第十二版','十二版增强'),('保纹理','十二版增强')]:
            for k in axes:
                diff=[db[s][newer][k]-db[s][older][k] for s in ids if db[s][newer][k] is not None]
                if not diff:continue
                stat.append(dict(Group=g,From=older,To=newer,Metric=k,N=len(diff),MeanDelta=mean(diff),MedianDelta=median(diff),Increased=sum(a>1e-8 for a in diff),Decreased=sum(a< -1e-8 for a in diff),Same=sum(abs(a)<=1e-8 for a in diff)))
    for s in IDS:
        r=db[s]
        t=dict(ID=s,Group=group(s),Extreme_pct=r['第十二版']['Extreme_pixels']/19200)
        for k in axes:
            for m in ['第十一版','第十二版','十二版增强']:
                t[m+'_'+k]=r[m][k]
            t['12-11_'+k]=r['第十二版'][k]-r['第十一版'][k] if r['第十二版'][k] is not None else None
        for k in ['PSNR','RGB_SSIM','DE00','Extreme_SSIM','Extreme_HF_RMSE']:
            source={m:r[m][k] for m in METHODS[1:] if r[m][k] is not None}
            func=min if k in ['DE00','Extreme_HF_RMSE'] else max
            t['最佳_'+k]=func(source,key=source.get) if source else None
        delta.append(t)
    write('分组汇总.csv',summaries)
    write('版本变化统计.csv',stat)
    write('逐图对比.csv',delta)
    scenes=json.loads((ROOT/'scenes.json').read_text(encoding='utf8'))
    for s in IDS:scenes[s]['data']=db[s]
    with (ROOT.parent/'结果'/'同口径明细.csv').open(encoding='utf-8-sig') as f:
        gh=[r for r in csv.DictReader(f) if r['Method'].startswith('GitHub')]
    payload=dict(scenes=scenes,groups=groups(),names=METHODS,gh=gh)
    (ROOT/'data.js').write_text('const archive='+json.dumps(payload,ensure_ascii=False,allow_nan=False)+';',encoding='utf8')
    print(len(scenes),len(summaries),len(stat),flush=True)
if __name__=='__main__':run()
