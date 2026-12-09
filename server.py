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