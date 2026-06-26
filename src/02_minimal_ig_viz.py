"""02 - Four things you can change in Captum, on one figure.

Panels:
  1) target   - which output class you explain
  2) method   - Saliency vs InputXGradient vs DeepLift vs IntegratedGradients
  3) baseline - the single biggest knob in IG
  4) n_steps  - integration resolution vs convergence delta
"""
import os

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")  # no GUI window; save straight to file
import matplotlib.pyplot as plt

from captum.attr import (
    IntegratedGradients,
    Saliency,
    InputXGradient,
    DeepLift,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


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
np.random.seed(123)
inp = torch.rand(2, 3)
zeros_baseline = torch.zeros(2, 3)

features = ["feat 0", "feat 1", "feat 2"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Captum on the Minimal Model: four things you can change", fontsize=15, weight="bold")

# ---- Panel 1: IG attributions, target 0 vs target 1 -------------------------
ig = IntegratedGradients(model)
attr_t0, _ = ig.attribute(inp, zeros_baseline, target=0, return_convergence_delta=True)
attr_t1, _ = ig.attribute(inp, zeros_baseline, target=1, return_convergence_delta=True)

ax = axes[0, 0]
x = np.arange(3)
w = 0.35
ax.bar(x - w / 2, attr_t0[0].detach().numpy(), w, label="target 0", color="#e15759")
ax.bar(x + w / 2, attr_t1[0].detach().numpy(), w, label="target 1", color="#4e79a7")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(features)
ax.set_title("1) CHANGE THE TARGET\nsame input, which output class you explain")
ax.set_ylabel("attribution")
ax.legend()

# ---- Panel 2: method comparison on sample 0, target 0 -----------------------
methods = {
    "Saliency": Saliency(model),
    "InputXGrad": InputXGradient(model),
    "DeepLift": DeepLift(model),
    "IntegratedGrad": IntegratedGradients(model),
}
ax = axes[0, 1]
xb = np.arange(3)
nbar = len(methods)
colors = ["#76b7b2", "#f28e2b", "#59a14f", "#b07aa1"]
for i, (name, method) in enumerate(methods.items()):
    if name in ("Saliency", "InputXGrad"):
        a = method.attribute(inp, target=0)              # no baseline
    else:
        a = method.attribute(inp, zeros_baseline, target=0)  # baseline-based
    ax.bar(xb + (i - nbar / 2) * 0.2, a[0].detach().numpy(), 0.2, label=name, color=colors[i])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(xb)
ax.set_xticklabels(features)
ax.set_title("2) CHANGE THE METHOD\neach answers a different question")
ax.legend(fontsize=8)

# ---- Panel 3: baseline sensitivity (the big one) ----------------------------
baselines = {
    "zeros": torch.zeros(2, 3),
    "ones": torch.ones(2, 3),
    "input mean": inp.mean(dim=0, keepdim=True).repeat(2, 1),
    "random": torch.rand(2, 3),
}
ax = axes[1, 0]
for i, (name, bl) in enumerate(baselines.items()):
    a, _ = ig.attribute(inp, bl, target=0, return_convergence_delta=True)
    ax.bar(xb + (i - len(baselines) / 2) * 0.2, a[0].detach().numpy(), 0.2, label=name)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(xb)
ax.set_xticklabels(features)
ax.set_title("3) CHANGE THE BASELINE  (biggest effect)\nIG explains input relative to this reference")
ax.set_ylabel("attribution")
ax.legend(fontsize=8)

# ---- Panel 4: convergence delta vs n_steps ----------------------------------
steps_list = [2, 5, 10, 25, 50, 100, 200, 500]
deltas = []
for n in steps_list:
    _, d = ig.attribute(inp, zeros_baseline, target=0, n_steps=n, return_convergence_delta=True)
    deltas.append(d.abs().max().item())
ax = axes[1, 1]
ax.plot(steps_list, deltas, "o-", color="#e15759")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("n_steps (integration resolution)")
ax.set_ylabel("max |convergence delta|")
ax.set_title("4) CHANGE n_steps\nmore steps means smaller error (completeness)")
ax.grid(True, which="both", ls=":", alpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(OUTPUT_DIR, "captum_viz.png")
plt.savefig(out, dpi=120)
print("Saved:", out)

print("\nIG target0 (sample0):", attr_t0[0].detach().numpy())
print("IG target1 (sample0):", attr_t1[0].detach().numpy())
print("Baseline sensitivity (sample0, target0):")
for name, bl in baselines.items():
    a, _ = ig.attribute(inp, bl, target=0, return_convergence_delta=True)
    print(f"  {name:11s}: {a[0].detach().numpy()}")
