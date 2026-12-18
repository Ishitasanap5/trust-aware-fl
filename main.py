
import argparse
import numpy as np
import torch
import yaml
import pandas as pd

from torch.utils.data import DataLoader, Subset
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from data import load_mnist, dirichlet_split
from models import SmallCNN
from client import local_train
import attacks
from server import aggregate, evaluate


# --------------------------------------------------
# 1. LOAD CONFIGURATION
# --------------------------------------------------

with open("config.yaml", "r") as file:
    cfg = yaml.safe_load(file)


# --------------------------------------------------
# 2. COMMAND LINE ARGUMENTS
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument("--alpha", type=float)
parser.add_argument("--attack", type=str)
parser.add_argument("--fraction", type=float)
parser.add_argument("--defense", type=str)

args = parser.parse_args()


# Override configuration using command line arguments

if args.defense is not None:
    cfg["defense"] = args.defense

if args.alpha is not None:
    cfg["dirichlet_alpha"] = args.alpha

if args.attack is not None:
    cfg["attack"] = args.attack

if args.fraction is not None:
    cfg["attack_fraction"] = args.fraction


# Default defense if not specified
cfg.setdefault("defense", "fedavg")


# --------------------------------------------------
# 3. SET RANDOM SEEDS
# --------------------------------------------------

torch.manual_seed(cfg["seed"])
np.random.seed(cfg["seed"])

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)
print("Defense:", cfg["defense"])
print("Attack:", cfg["attack"])


# --------------------------------------------------
# 4. LOAD MNIST DATASET
# --------------------------------------------------

train, test = load_mnist()

splits = dirichlet_split(
    train.targets.numpy(),
    cfg["n_clients"],
    cfg["dirichlet_alpha"],
    cfg["seed"]
)

client_data = [
    Subset(train, idx) for idx in splits
]

test_loader = DataLoader(
    test,
    batch_size=1000,
    shuffle=False
)


# --------------------------------------------------
# 5. SELECT MALICIOUS CLIENTS
# --------------------------------------------------

if cfg["attack"] != "none":
    n_mal = round(
        cfg["n_clients"] * cfg["attack_fraction"]
    )
else:
    n_mal = 0

mal_rng = np.random.default_rng(cfg["seed"] + 1)

malicious = set(
    int(c) for c in mal_rng.choice(
        cfg["n_clients"],
        n_mal,
        replace=False
    )
)

print("Malicious clients:", sorted(malicious))


# --------------------------------------------------
# 6. INITIALIZE GLOBAL MODEL
# --------------------------------------------------

global_model = SmallCNN().to(device)

rng = np.random.default_rng(cfg["seed"])

history = []
attackers_per_round = []


# --------------------------------------------------
# 7. FEDERATED LEARNING TRAINING
# --------------------------------------------------

for rnd in range(1, cfg["rounds"] + 1):

    print(f"\nStarting round {rnd}/{cfg['rounds']}")

    # Randomly select participating clients
    chosen = rng.choice(
        cfg["n_clients"],
        cfg["clients_per_round"],
        replace=False
    )

    # Check whether attack is active this round
    active = attacks.is_active(cfg, rnd)

    deltas = []
    sizes = []
    n_bad = 0

    # --------------------------------------------------
    # 8. CLIENT LOCAL TRAINING
    # --------------------------------------------------

    for cid in chosen:

        cid = int(cid)

        bad = (cid in malicious) and active

        # Train client model
        delta = local_train(
            global_model,
            client_data[cid],
            cfg,
            device,
            flip_labels=(
                bad and
                attacks.attack_type(cfg) == "label_flip"
            )
        )

        # Apply model poisoning if client is malicious
        if bad:

            delta = attacks.poison_delta(delta, cfg)

            n_bad += 1

        deltas.append(delta)

        sizes.append(len(client_data[cid]))

    # --------------------------------------------------
    # 9. SERVER AGGREGATION / DEFENSE
    # --------------------------------------------------

    update = aggregate(
        deltas,
        sizes,
        cfg
    )

    # Update global model parameters
    new_weights = (
        parameters_to_vector(
            global_model.parameters()
        ).detach() + update
    )

    vector_to_parameters(
        new_weights,
        global_model.parameters()
    )

    # --------------------------------------------------
    # 10. GLOBAL MODEL EVALUATION
    # --------------------------------------------------

    acc = evaluate(
        global_model,
        test_loader,
        device
    )

    history.append(acc)
    attackers_per_round.append(n_bad)

    print(
        f"Round {rnd:02d} | "
        f"Attackers: {n_bad} | "
        f"Accuracy: {acc:.4f}"
    )


# --------------------------------------------------
# 11. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

name = (
    f"results_{cfg['defense']}_"
    f"{cfg['attack']}_"
    f"f{cfg['attack_fraction']}_"
    f"a{cfg['dirichlet_alpha']}.csv"
)

results = pd.DataFrame({
    "round": range(1, len(history) + 1),
    "accuracy": history,
    "attackers": attackers_per_round
})

results.to_csv(name, index=False)

print("\nTraining completed!")
print("Results saved to:", name)
