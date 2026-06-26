"""EXERCISE - implement "Expected Gradients" style attribution.

A single zero baseline is an arbitrary anchor that can flip your conclusions
(see script 02, Panel 3). Averaging IG over a *distribution* of baselines gives
a more robust, less arbitrary explanation. Fill in expected_gradients() below.
"""
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients


class MinimalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(3, 3)
        self.relu = nn.ReLU()
        self.lin2 = nn.Linear(3, 2)
        self.lin1.weight = nn.Parameter(torch.arange(-4.0, 5.0).view(3, 3))
        self.lin1.bias = nn.Parameter(torch.zeros(1, 3))
        self.lin2.weight = nn.Parameter(torch.arange(-3.0, 3.0).view(2, 3))
        self.lin2.bias = nn.Parameter(torch.ones(1, 2))

    def forward(self, x):
        return self.lin2(self.relu(self.lin1(x)))


model = MinimalMLP().eval()
torch.manual_seed(123)
inp = torch.rand(2, 3)
ig = IntegratedGradients(model)


# ---------------------------------------------------------------------------
# YOUR TURN (about 6-10 lines). Instead of ONE baseline, average IG over a
# *sample* of random baselines.
#
# Design choices YOU make here (this is the learning part):
#   - How many baseline samples? (more = smoother but slower)
#   - What distribution? (uniform rand? gaussian? sampled from real data?)
#   - How to aggregate? (mean is standard, but reporting std as an uncertainty
#     estimate is a genuinely useful addition)
# ---------------------------------------------------------------------------
def expected_gradients(model, inp, target, n_baselines=50):
    """Return mean (and optionally std) of IG attributions over many baselines."""
    # TODO: implement me
    #   1. create n_baselines random baselines shaped like inp
    #   2. for each, compute ig.attribute(inp, baseline, target=target)
    #   3. stack them and return the mean across baselines
    raise NotImplementedError


if __name__ == "__main__":
    attr = expected_gradients(model, inp, target=0, n_baselines=50)
    print("Expected-Gradients attribution (sample 0, target 0):")
    print(attr[0].detach().numpy())
