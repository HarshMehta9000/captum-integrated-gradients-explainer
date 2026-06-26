"""01 - The minimal model: a first Integrated Gradients attribution.

A deliberately minimal hand-weighted network (Captum's canonical
getting-started example). The weights are set deterministically, so
attributions are fully reproducible and verifiable by hand.
"""
import numpy as np

import torch
import torch.nn as nn

from captum.attr import IntegratedGradients


class MinimalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(3, 3)
        self.relu = nn.ReLU()
        self.lin2 = nn.Linear(3, 2)

        # deterministic weights and biases for reproducibility
        self.lin1.weight = nn.Parameter(torch.arange(-4.0, 5.0).view(3, 3))
        self.lin1.bias = nn.Parameter(torch.zeros(1, 3))
        self.lin2.weight = nn.Parameter(torch.arange(-3.0, 3.0).view(2, 3))
        self.lin2.bias = nn.Parameter(torch.ones(1, 2))

    def forward(self, x):
        return self.lin2(self.relu(self.lin1(x)))


model = MinimalMLP().eval()

torch.manual_seed(123)
np.random.seed(123)

inp = torch.rand(2, 3)
baseline = torch.zeros(2, 3)

ig = IntegratedGradients(model)
attributions, delta = ig.attribute(
    inp, baseline, target=0, return_convergence_delta=True
)

print("IG Attributions:\n", attributions)
print("Convergence Delta:", delta)
