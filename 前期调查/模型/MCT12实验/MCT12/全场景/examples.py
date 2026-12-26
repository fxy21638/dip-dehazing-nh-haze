"""Same-pixel crops of selected scenes for the report."""
import json,csv
from PIL import Image,ImageDraw
from Dehamer.figures import font
from .measure import ROOT
index=json.loads((ROOT/'scenes.json').read_text(encoding='utf8'))
stats={r['ID']:r for r in csv.DictReader((ROOT/'逐图对比.csv').open(encoding='utf-8-sig'))}
ids=['N54','N53','N41','N33','D25','D30']
names=['有雾输入','第十一版','第十二版','十二版增强','无雾参考']
W,H=260,154
board=Image.new('RGB',(1360,96+len(ids)*(H+44)),'#f1f5f4')
draw=ImageDraw.Draw(board)
def label(x,y,t,size,c='#173643'):
    draw.text((x,y),t,fill=c,font=font(size,True))
label(16,10,'浓雾区域局部对照',28)
label(386,18,'原尺寸裁剪   /   每行标注为整图指标的变化量（第十二版减第十一版）',18,'#48646a')
for j,m in enumerate(names):
    label(16+266*j,55,m,21,'#03745e' if j==2 else '#173643')
for i,s in enumerate(ids):
    z=index[s]
    a=stats[s]
    x,y=z['roi']
    x+=70
    y+=43
    top=88+i*(H+44)
    label(16,top,s+'    '+z['group'],18)
    label(273,top,f"PSNR  {float(a['12-11_PSNR']):+.4f} dB          SSIM  {float(a['12-11_RGB_SSIM']):+.6f}          ΔE00  {float(a['12-11_DE00']):+.4f}",17)
    label(1110,top,f"左上角  ({x}, {y})",16,'#48646a')
    for j,m in enumerate(names):
        with Image.open(ROOT/z['paths'][m]) as im:board.paste(im.crop((x,y,x+W,y+H)),(16+266*j,top+31))
board.save(ROOT/'代表场景局部对照.png')
