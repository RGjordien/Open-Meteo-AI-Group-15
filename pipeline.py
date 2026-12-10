"""MVP klasifikasi US AQI satu jam ke depan (WIB)."""
import argparse, bisect, csv, json, math, pickle
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score
from acquire import ROOT, HOUR, GRID, VARS, load, dump, acquire

OUT=ROOT/'hasil'; DATA=ROOT/'data'/'olahan'; CUT=datetime(2026,11,1)
LAGS=(1,2,3,24); CLASSES=['Baik','Sedang','Tidak sehat bagi kelompok sensitif','Tidak sehat','Sangat tidak sehat','Berbahaya']
NAMES=[f'{k}_lag{i}' for i in LAGS for k in VARS]

def label(v): return bisect.bisect_left([50,100,150,200,300],math.floor(v+0.5))

def valid(v): return isinstance(v,(float,int)) and math.isfinite(v) and v>=0

def series():
    history={}
    for m in range(1,12):
        h=load(m)
        for j,t in enumerate(h['time']): history[datetime.fromisoformat(t)]=[h[k][j] for k in VARS]
    return history

def features(history,target):
    x=[v for lag in LAGS for v in history.get(target-lag*HOUR,[None]*len(VARS))]; return x if all(map(valid,x)) else None

def table(path,header,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

def score(y,p):
    return dict(accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),macro_f1=f1_score(y,p,labels=np.unique(y),average='macro',zero_division=0),weighted_f1=f1_score(y,p,average='weighted',zero_division=0),matrix=confusion_matrix(y,p,labels=range(6)).tolist())

def figures(result):
    for name,s in result['metrics'].items():
        im=Image.new('RGB',(540,400),'white'); d=ImageDraw.Draw(im); d.text((20,15),'Matriks uji: '+name+' | baris: aktual, kolom: prediksi',fill='black',font_size=18)
        for i,row in enumerate(s['matrix']):
            d.text((45,92+47*i),str(i),fill='black'); d.text((92+63*i,54),str(i),fill='black')
            for j,v in enumerate(row):
                x=66+63*j; y=76+47*i; q=int(160*v/max(1,max(map(max,s['matrix'])))); d.rectangle((x,y,x+61,y+45),fill=(225-q,240-q//2,248)); d.text((x+16,y+14),str(v),fill='black',font_size=16)
        d.text((20,370),'Kode kelas 0-5 mengikuti urutan pada README dan hasil.json.',fill='black'); im.save(OUT/(name+'_matriks.png'))
    im=Image.new('RGB',(830,380),'white'); d=ImageDraw.Draw(im); d.text((15,12),'Distribusi target (%) | latih: biru, uji: jingga',fill='black',font_size=20)
    for i,c in enumerate(CLASSES):
        y=55+52*i; d.text((15,y+5),c,fill='black',font_size=14)
        for j,(split,color) in enumerate([('train','#21608a'),('test','#d96720')]):
            counts=result['distribution'][split]; pct=100*counts[i]/sum(counts); yy=y+19*j; w=int(4.8*pct); d.rectangle((260,yy,260+w,yy+13),fill=color); d.text((266+w,yy),f'{pct:.1f}%',fill='black')
    im.save(OUT/'distribusi.png')

def run():
    OUT.mkdir(exist_ok=True); DATA.mkdir(parents=True,exist_ok=True); h=series(); rows=[]; excluded=[]
    for target,values in h.items():
        x=features(h,target)
        if x is None or not valid(values[-1]): excluded.append((target,'lag tidak lengkap' if x is None else 'target invalid')); continue
        rows.append((target,x,label(values[-1])))
    train=[r for r in rows if r[0]<CUT]; test=[r for r in rows if r[0]>=CUT]; assert train[-1][0]<test[0][0] and min(LAGS)>=1
    table(DATA/'fitur.csv',['target_wib','origin_wib','split',*NAMES,'kelas'],((t,t-HOUR,'train' if t<CUT else 'test',*x,y) for t,x,y in rows)); table(DATA/'eksklusi.csv',['target_wib','alasan'],excluded)
    X,Y=[r[1] for r in train],[r[2] for r in train]; xt,yt=[r[1] for r in test],[r[2] for r in test]; model=RandomForestClassifier(n_estimators=200,min_samples_leaf=2,random_state=42,n_jobs=1).fit(X,Y)
    mode=int(np.bincount(Y).argmax()); pred={'rf':model.predict(xt),'persistensi':[label(x[4]) for x in xt],'modus':[mode]*len(xt)}
    table(DATA/'prediksi.csv',['target_wib','aktual',*pred],zip([r[0] for r in test],yt,*pred.values())); metrics={k:score(yt,p) for k,p in pred.items()}
    result=dict(source='Open-Meteo / CAMS',grid=GRID,timezone='Asia/Jakarta',classes=CLASSES,raw_slots=len(h),excluded=len(excluded),n_train=len(train),n_test=len(test),distribution={k:np.bincount(v,minlength=6).tolist() for k,v in [('train',Y),('test',yt)]},metrics=metrics,mode=mode,audit=dict(train_target=[str(train[0][0]),str(train[-1][0])],test_target=[str(test[0][0]),str(test[-1][0])],lag_hours_before_target=LAGS,target_overlap=len({r[0] for r in train}&{r[0] for r in test}),features=NAMES,fit='train only',test_protocol='rolling one-hour ahead, model fixed'))
    with (OUT/'rf.pkl').open('wb') as f: pickle.dump(model,f)
    figures(result); dump(OUT/'hasil.json',result); print(json.dumps(result))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['run','predict','acquire']); p.add_argument('--origin',help='WIB YYYY-MM-DDTHH:00 (default: jam terakhir arsip)'); args=p.parse_args()
    if args.command=='acquire': acquire(); return
    if args.command=='run': run(); return
    h=series(); origin=datetime.fromisoformat(args.origin) if args.origin else max(h); x=features(h,origin+HOUR)
    if x is None: p.error('Riwayat lag pada origin tidak lengkap')
    with (OUT/'rf.pkl').open('rb') as f: m=pickle.load(f)
    print(json.dumps(dict(origin_wib=str(origin),target_wib=str(origin+HOUR),kategori=CLASSES[int(m.predict([x])[0])])))

if __name__=='__main__': main()
