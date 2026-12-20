"""Recompute the paired clean-to-marked changes for section 4.2."""
from pathlib import Path
import numpy as np
import csv,sys
out=Path(__file__).resolve().parent/("repeat" if "--repeat" in sys.argv else "results")
y=np.load(out/"labels.npz")["truth"]
with (out/"paired.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["group","seed","source_count","clean_correct","changed","marked_pred_5","correct_to_5","correct_to_5_pct"])
    for g,mode in [("reference","pattern"),("one_dot","dot"),("one_pattern","pattern")]:
        for seed in [42,123,2026]:
            with np.load(out/f"{seed}_{g}.npz") as z:
                c=z["clean"][y==1];a=z[mode][y==1]
            ok=(c==1).sum(); changed=(c!=a).sum();t=((c==1)&(a==5)).sum()
            w.writerow([g,seed,len(c),ok,changed,(a==5).sum(),t,100*t/ok])
            print(g,seed,changed,t,ok)

