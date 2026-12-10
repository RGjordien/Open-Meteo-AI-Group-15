import unittest, csv, json
from datetime import datetime
from PIL import Image
from pipeline import features,label,series,CUT,HOUR,OUT,DATA,LAGS,VARS

class PipelineTests(unittest.TestCase):
    def test_thresholds(self):
        for i,v in enumerate([50,100,150,200,300]):
            self.assertEqual(label(v+.49),i); self.assertEqual(label(v+.5),i+1)

    def test_no_future_and_no_gap_bridging(self):
        h={CUT-i*HOUR:[i]*5 for i in range(-1,25)}; before=features(h,CUT)
        h[CUT]=h[CUT+HOUR]=[999]*5
        self.assertEqual(before,features(h,CUT)); self.assertEqual(before,[i for i in [1,2,3,24] for _ in range(5)])
        del h[CUT-2*HOUR]; self.assertIsNone(features(h,CUT))

    def test_features_against_raw_every_row(self):
        h=series(); self.assertEqual(len(h),7968); n=[0,0]; seen=set()
        with (DATA/'fitur.csv').open() as f:
            for r in csv.DictReader(f):
                t=datetime.fromisoformat(r['target_wib']); self.assertNotIn(t,seen); seen.add(t); self.assertEqual(datetime.fromisoformat(r['origin_wib']),t-HOUR); self.assertEqual(r['split'],'train' if t<CUT else 'test'); n[int(t>=CUT)]+=1
                self.assertEqual(int(r['kelas']),label(h[t][-1])); self.assertEqual([float(r[f'{k}_lag{i}']) for i in LAGS for k in VARS],sum((h[t-i*HOUR] for i in LAGS),[]))
        self.assertEqual(n,[7272,672])

    def test_outputs_and_baselines(self):
        s=json.loads((OUT/'hasil.json').read_bytes()); h=series(); counts=s['distribution']['train']; mode=counts.index(max(counts))
        with (DATA/'prediksi.csv').open() as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),672)
        for i,r in enumerate(rows):
            t=CUT+i*HOUR; self.assertEqual(datetime.fromisoformat(r['target_wib']),t); self.assertEqual(int(r['aktual']),label(h[t][-1])); self.assertEqual(int(r['persistensi']),label(h[t-HOUR][-1])); self.assertEqual(int(r['modus']),mode)
        for method,stats in s['metrics'].items():
            matrix=[[0]*6 for _ in range(6)]
            for r in rows: matrix[int(r['aktual'])][int(r[method])]+=1
            self.assertEqual(matrix,stats['matrix']); self.assertAlmostEqual(sum(matrix[i][i] for i in range(6))/len(rows),stats['accuracy'])
        for name in ['distribusi','rf_matriks','modus_matriks','persistensi_matriks']:
            with Image.open(OUT/(name+'.png')) as image: self.assertEqual(image.format,'PNG'); image.verify()

if __name__=='__main__': unittest.main()
