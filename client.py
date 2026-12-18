import copy
import torch
from torch.utils.data import DataLoader
from torch.nn.utils import parameters_to_vector

from attacks import poison_labels

def local_train(global_model, dataset, cfg, device, flip_labels=False):
    model = copy.deepcopy(global_model).to(device)      # client gets its own copy
    model.train()
    start = parameters_to_vector(model.parameters()).detach().clone()

    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(cfg["local_epochs"]):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if flip_labels:
                y = poison_labels(y)                    # data poisoning 
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()

    end = parameters_to_vector(model.parameters()).detach()
    return end - start                                 