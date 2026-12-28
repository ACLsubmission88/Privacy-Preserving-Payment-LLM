"""Check arithmetic of reported reference counts, not model performance."""
import csv
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'results/table2/Table2_reference_metrics.csv'
with p.open() as f:
    for r in csv.DictReader(f):
        n,c=int(r['test_n']),int(r['correct_count']); a=float(r['paper_accuracy'])
        if not 0<=c<=n or abs(c/n-a)>0.00005: raise ValueError(r)
        print(f"{r['condition']}: {c}/{n} = {c/n:.2%}")
