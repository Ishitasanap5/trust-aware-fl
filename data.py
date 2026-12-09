import numpy as np
from torchvision import datasets, transforms

def load_mnist():
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train = datasets.MNIST("./data", train=True, download=True, transform=tf)
    test = datasets.MNIST("./data", train=False, download=True, transform=tf)
    return train, test

def dirichlet_split(labels, n_clients, alpha, seed=0):
    """For each digit class, split its samples among clients using
    random proportions drawn from a Dirichlet distribution."""
    rng = np.random.default_rng(seed)
    client_idxs = [[] for _ in range(n_clients)]
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        p = rng.dirichlet([alpha] * n_clients)           # proportions summing to 1
        cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
        for i, part in enumerate(np.split(idx, cuts)):
            client_idxs[i] += part.tolist()
    return client_idxs