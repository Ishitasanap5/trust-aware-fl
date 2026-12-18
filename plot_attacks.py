import glob
import pandas as pd
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))
for f in sorted(glob.glob("results_*_f*_a0.5.csv")):
    df = pd.read_csv(f)
    label = f.replace("results_", "").replace("_a0.5.csv", "")
    plt.plot(df["round"], df["accuracy"], label=label)

plt.xlabel("Round")
plt.ylabel("Test accuracy")
plt.title("FedAvg under attack (non-IID, alpha=0.5)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("fedavg_under_attack.png", dpi=150)
plt.show()