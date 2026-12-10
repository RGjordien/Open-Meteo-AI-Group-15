"""Grafik nilai indeks harian dari arsip November (tanpa jaringan)."""
from pathlib import Path
import json
from statistics import mean
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent; src=json.loads((R/'data/mentah/2026-11.json').read_text('utf-8-sig'))['hourly']; days={}
for t,v in zip(src['time'],src['us_aqi']):
 if v is not None:days.setdefault(t[:10],[]).append(v)
days=sorted(days.items());assert len(days)==28
im=Image.new('RGB',(880,380),'white');d=ImageDraw.Draw(im);d.text((25,10),'US AQI  |  1-28 November 2026, WIB',fill='#172d46',font_size=23);xmin,xmax,ymin,ymax=65,835,310,66;lo=10*(min(min(v) for _,v in days)//10);hi=10*(max(max(v) for _,v in days)//10+1);x=lambda i:xmin+(xmax-xmin)*i/27;y=lambda v:ymin+(ymax-ymin)*(v-lo)/(hi-lo)
for val in range(int(lo),int(hi)+1,10):d.line((xmin,y(val),xmax,y(val)),fill='#d5dade');d.text((22,y(val)-7),str(val),fill='#344359',font_size=16)
pts=[]
for i,(t,v) in enumerate(days):
 d.line((x(i),y(min(v)),x(i),y(max(v))),fill='#aecadb',width=6);pts.append((x(i),y(mean(v))))
 if i in [0,6,13,20,27]:d.text((x(i)-6,ymin+10),t[-2:],fill='#344359',font_size=17)
d.line(pts,fill='#164c78',width=4);d.text((65,350),'Tanggal (November)   |   Garis biru: rerata harian; batang: minimum-maksimum per jam',fill='#164c78',font_size=16);im.save(R/'hasil/seri_november.png')
