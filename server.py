import torch

def fedavg(deltas, sizes):
    """Average client deltas, giving clients with more data more weight."""
    w = torch.tensor(sizes, dtype=torch.float32, device=deltas[0].device)
    w = w / w.sum()
    stacked = torch.stack(deltas)              # shape: (n_clients, n_weights)
    return (w[:, None] * stacked).sum(dim=0)

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(loader.dataset)

def coord_median(deltas):
    stacked = torch.stack(deltas)                  # (n_clients, n_weights)
    s, _ = stacked.sort(dim=0)                     # sort each weight across clients
    n = s.shape[0]
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2         # even n: average the two middle values

def trimmed_mean(deltas, trim_ratio):
    stacked = torch.stack(deltas)
    n = stacked.shape[0]
    k = int(trim_ratio * n)                        # how many to cut from each end
    s, _ = stacked.sort(dim=0)
    return s[k:n - k].mean(dim=0)

def krum(deltas, f):
    stacked = torch.stack(deltas)
    n = stacked.shape[0]
    d2 = torch.cdist(stacked, stacked) ** 2        # squared distance between every pair
    m = n - f - 2                                  # how many neighbours to count
    scores = []
    for i in range(n):
        others = torch.cat([d2[i, :i], d2[i, i + 1:]])   # distances to everyone but itself
        scores.append(others.sort().values[:m].sum())
    return stacked[int(torch.argmin(torch.stack(scores)))]

def aggregate(deltas, sizes, cfg):
    name = cfg.get("defense", "fedavg")
    if name == "fedavg":
        return fedavg(deltas, sizes)
    if name == "median":
        return coord_median(deltas)
    if name == "trimmed_mean":
        return trimmed_mean(deltas, cfg["trim_ratio"])
    if name == "krum":
        return krum(deltas, cfg["krum_f"])
    raise ValueError(f"unknown defense: {name}")



# pytorch - Mathematical operations.
#- Tensor manipulation. A tensor is a data structure used to store numerical values.
#- Calculating distances between client updates.
#- Sorting values.
#- Aggregating model updates.

#deltas - change in model parameters after a client performs local training.