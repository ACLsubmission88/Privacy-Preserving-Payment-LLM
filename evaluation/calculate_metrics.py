"""Evaluate a single binary prediction export; never align different exports by row."""
import argparse, csv, json
from pathlib import Path

def metrics(rows, gold='gold_label', pred='prediction'):
    tn=fp=fn=tp=0
    for i,r in enumerate(rows,1):
        a,b=str(r[gold]).strip(),str(r[pred]).strip()
        if a not in ('0','1') or b not in ('0','1'):
            raise ValueError(f'Invalid binary label at record {i}')
        if a=='0' and b=='0': tn+=1
        elif a=='0': fp+=1
        elif b=='0': fn+=1
        else: tp+=1
    n=tn+fp+fn+tp
    if not n: raise ValueError('Empty prediction file')
    def div(a,b): return a/b if b else 0.0
    return dict(n=n,correct=tn+tp,accuracy=(tn+tp)/n,tn=tn,fp=fp,fn=fn,tp=tp,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),macro_f1=(div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn))/2)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('file',type=Path); p.add_argument('--gold',default='gold_label'); p.add_argument('--pred',default='prediction'); a=p.parse_args()
    with a.file.open(encoding='utf-8-sig') as f:
        rows=csv.DictReader(f) if a.file.suffix.lower()=='.csv' else (json.loads(l) for l in f if l.strip())
        print(json.dumps(metrics(rows,a.gold,a.pred),indent=2))
if __name__=='__main__': main()
