import glob
import pandas as pd

rows = []
for f in sorted(glob.glob("results_*_f*_a0.5.csv")):
    df = pd.read_csv(f)
    last = df["accuracy"].tail(10)
    rows.append({
        "run": f.replace("results_", "").replace("_a0.5.csv", ""),
        "final": df["accuracy"].iloc[-1],
        "mean_last10": last.mean(),
        "min_last10": last.min(),
    })
print(pd.DataFrame(rows).round(4).to_string(index=False))