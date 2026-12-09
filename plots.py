import glob
import pandas as pd
import matplotlib.pyplot as plt

for f in sorted(glob.glob("results_alpha*.csv")):
    df = pd.read_csv(f)
    label = f.replace("results_", "").replace(".csv", "")
    plt.plot(df["round"], df["accuracy"], label=label)

plt.xlabel("Round")
plt.ylabel("Test accuracy")
plt.title("FedAvg on MNIST: effect of non-IID data")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("alpha_comparison.png", dpi=150)
plt.show()