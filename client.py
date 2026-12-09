import copy
import torch
from torch.utils.data import DataLoader
from torch.nn.utils import parameters_to_vector

def local_train(global_model, dataset, cfg, device):
    model = copy.deepcopy(global_model).to(device)      # client gets its own copy
    model.train()
    start = parameters_to_vector(model.parameters()).detach().clone()

    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(cfg["local_epochs"]):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()   # work out how to change weights
            opt.step()                        # change them

    end = parameters_to_vector(model.parameters()).detach()
    return end - start                         # the delta: one flat vector