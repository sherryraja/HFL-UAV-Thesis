# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List


class DroneNet(nn.Module):
    """
    Small CNN - same as used in the DHFL paper.
    Each drone trains this model locally on its own data.
    """
    def __init__(self):
        super(DroneNet, self).__init__()
        self.conv1      = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2      = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1        = nn.Linear(320, 50)
        self.fc2        = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def get_weights(model: DroneNet) -> List[np.ndarray]:
    """Pull weights OUT of model - ready to send to base station."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_weights(model: DroneNet, weights: List[np.ndarray]):
    """Push received weights INTO model - after getting global model."""
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict  = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)


def train(
    model: DroneNet,
    data_loader,
    iterations: int = 1,
    lr: float = 0.01
):
    """Perform exactly `iterations` mini-batch SGD updates."""
    if iterations <= 0:
        raise ValueError("iterations must be greater than zero")

    if len(data_loader) == 0:
        raise ValueError("Cannot train with an empty data loader")

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9
    )
    model.train()
    batches = iter(data_loader)

    for _ in range(iterations):
        try:
            data, target = next(batches)
        except StopIteration:
            batches = iter(data_loader)
            data, target = next(batches)

        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()


def test(model: DroneNet, data_loader):
    """
    Measure accuracy of the global model.
    Used by global server after each aggregation round.
    """
    model.eval()
    loss, correct = 0.0, 0
    with torch.no_grad():
        for data, target in data_loader:
            output  = model(data)
            loss   += F.nll_loss(output, target, reduction='sum').item()
            pred    = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    total = len(data_loader.dataset)
    return loss / total, correct / total