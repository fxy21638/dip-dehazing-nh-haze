"""Reuse V10 full-image RGB SSIM and CIEDE2000 implementation, with published GitHub data."""
from pathlib import Path
import csv
from statistics import mean
from MCT10.benchmark import DATA,ROOT as PREV,KEYS,read,write,metrics

OUT=Path(__file__).resolve().parent/"结果"
NAMES=["第十一版","保纹理","固定深度","第十二版","十二版增强","GitHub ep13","GitHub ep29"]


def main():
    rows=[]
    for name in NAMES:
        if name.startswith("GitHub"):
            with (PREV/("github_"+name.split()[1]+".csv")).open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    rows.append(dict(Method=name,ID=r["id"],Source="仓库报告",**{k:float(r[k]) for k in KEYS}))
        else:
            for i in range(51,56):
                pred=(PREV.parent/"MCT11"/"结果" if name in NAMES[:2] else OUT)/name/f"N{i}.png"
                vals=metrics(read(DATA/f"{i}_hazy.png"),read(DATA/f"{i}_GT.png"),read(pred))
                rows.append(dict(Method=name,ID=str(i),Source="本地实测",**vals))
                print(name,i,round(vals["psnr"],4),round(vals["ssim"],5),round(vals["de00_mean"],4),flush=True)
    summary=[]
    for name in NAMES:
        items=[r for r in rows if r["Method"]==name]
        assert [r["ID"] for r in items]==list(map(str,range(51,56)))
        avg={k:mean(float(r[k]) for r in items) for k in KEYS}
        summary.append(dict(Method=name,Source=items[0]["Source"],**avg))
        print(name,*[round(v,6) for v in avg.values()],flush=True)
    write(OUT/"同口径明细.csv",rows)
    write(OUT/"同口径汇总.csv",summary)


if __name__=="__main__":main()
