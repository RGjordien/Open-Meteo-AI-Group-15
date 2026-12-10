"""Acquire monthly Open-Meteo CAMS responses; never substitute another grid."""
import calendar, hashlib, json, shutil, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'data'/'mentah'
ARCHIVE = ROOT.parents[1]/'jakarta_tanpa_key'/'hasil'
VARS = ['pm2_5','pm10','nitrogen_dioxide','ozone','us_aqi']
GRID = (-6.199997,106.899994)
HOUR = timedelta(hours=1)

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),encoding='utf8')

def validate(obj, month):
    days = 28 if month == 11 else calendar.monthrange(2026,month)[1]
    expected = [(datetime(2026,month,1)+i*HOUR).isoformat(timespec='minutes') for i in range(days*24)]
    h = obj['hourly']; u = obj['hourly_units']
    if h['time'] != expected or any(len(h[k]) != len(expected) for k in VARS): raise ValueError('Slot waktu tidak lengkap atau tidak urut')
    if obj['utc_offset_seconds'] != 25200 or any(abs(obj[k]-g)>0.0001 for k,g in zip(('latitude','longitude'),GRID)): raise ValueError('Grid/zona tidak sesuai')
    if u['us_aqi']!='USAQI' or any(u[k].replace('μ','µ')!='µg/m³' for k in VARS[:-1]): raise ValueError('Satuan berubah')
    return h

def acquire():
    RAW.mkdir(exist_ok=True,parents=True)
    for month in range(1,12):
        date=f'2026-{month:02}'
        path=RAW/(date+'.json'); meta=RAW/(date+'.meta.json')
        if path.exists() and meta.exists():
            load(month); continue
        if month==11:
            raw=(ARCHIVE/'mentah.json').read_bytes(); info=json.loads((ARCHIVE/'metadata.json').read_bytes()); info['asal']='jakarta_tanpa_key/hasil/mentah.json'
        else:
            url='https://air-quality-api.open-meteo.com/v1/air-quality?'+urlencode(dict(latitude=-6.2,longitude=106.85,hourly=','.join(VARS),timezone='Asia/Jakarta',start_date=date+'-01',end_date=date+f'-{calendar.monthrange(2026,month)[1]:02}'))
            for attempt in range(3):
                try:
                    with urlopen(url,timeout=90) as response: raw=response.read()
                    break
                except OSError:
                    if attempt==2: raise
                    time.sleep(2**attempt)
            info=dict(url=url,diunduh_utc=datetime.now(timezone.utc).isoformat(),asal='Open-Meteo / CAMS')
        validate(json.loads(raw),month); info['sha256']=hashlib.sha256(raw).hexdigest(); path.write_bytes(raw); dump(meta,info); print(date,len(raw),flush=True)

def load(month):
    stem=f'2026-{month:02}'; raw=(RAW/(stem+'.json')).read_bytes(); meta=json.loads((RAW/(stem+'.meta.json')).read_bytes())
    if hashlib.sha256(raw).hexdigest()!=meta['sha256']: raise ValueError('SHA-256 berbeda: '+stem)
    return validate(json.loads(raw),month)

if __name__=='__main__': acquire()
