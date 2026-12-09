import numpy as np, torch, yaml
from torch.utils.data import DataLoader, Subset
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from data import load_mnist, dirichlet_split
from models import SmallCNN
from client import local_train
from server import fedavg, evaluate

cfg = yaml.safe_load(open("config.yaml"))
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, default=None)
args = parser.parse_args()
if args.alpha is not None:
    cfg["dirichlet_alpha"] = args.alpha
torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"

train, test = load_mnist()
splits = dirichlet_split(train.targets.numpy(), cfg["n_clients"],
                         cfg["dirichlet_alpha"], cfg["seed"])
client_data = [Subset(train, idx) for idx in splits]
test_loader = DataLoader(test, batch_size=1000)

global_model = SmallCNN().to(device)
rng = np.random.default_rng(cfg["seed"])
history = []

for rnd in range(1, cfg["rounds"] + 1):
    chosen = rng.choice(cfg["n_clients"], cfg["clients_per_round"], replace=False)

    deltas, sizes = [], []
    for cid in chosen:
        deltas.append(local_train(global_model, client_data[cid], cfg, device))
        sizes.append(len(client_data[cid]))

    update = fedavg(deltas, sizes)
    new_weights = parameters_to_vector(global_model.parameters()).detach() + update
    vector_to_parameters(new_weights, global_model.parameters())

    acc = evaluate(global_model, test_loader, device)
    history.append(acc)
    print(f"round {rnd:02d} | accuracy {acc:.4f}")

import pandas as pd
pd.DataFrame({"round": range(1, len(history) + 1), "accuracy": history}).to_csv(
f"results_alpha{cfg['dirichlet_alpha']}.csv", index=False)