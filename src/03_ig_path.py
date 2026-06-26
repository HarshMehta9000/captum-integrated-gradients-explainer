"""03 - Animate the Integrated Gradients PATH on the minimal model.

IG integrates the gradient along the straight line baseline -> input:
    x(alpha) = baseline + alpha * (input - baseline),   alpha in [0, 1]
    attribution_i = (input_i - baseline_i) * integral_0^1 dF/dx_i(x(alpha)) d alpha

We compute the gradient at many alpha values, plot the curves, and show the
running integral converge to the value captum's IG returns.

Outputs: ig_path_static.png, ig_path.gif
"""
import os

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from captum.attr import IntegratedGradients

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
inp = torch.rand(2, 3)[0:1]          # sample 0, shape (1,3)
baseline = torch.zeros(1, 3)
target = 0
diff = (inp - baseline)

# ---- compute gradient along the path -----------------------------------
alphas = np.linspace(0, 1, 201)
grads = np.zeros((len(alphas), 3))
for k, a in enumerate(alphas):
    x = (baseline + a * diff).clone().detach().requires_grad_(True)
    out = model(x)[0, target]
    out.backward()
    grads[k] = x.grad[0].numpy()

diff_np = diff[0].numpy()
integrand = grads * diff_np
cum_attr = np.zeros_like(integrand)
for i in range(3):
    cum_attr[:, i] = np.concatenate(([0], np.cumsum(
        (integrand[1:, i] + integrand[:-1, i]) / 2 * np.diff(alphas))))

ig = IntegratedGradients(model)
captum_attr, delta = ig.attribute(inp, baseline, target=target,
                                  n_steps=200, return_convergence_delta=True)
captum_attr = captum_attr[0].detach().numpy()

print("Final running integral :", cum_attr[-1])
print("Captum IG attribution  :", captum_attr)
print("Match (max abs diff)   :", np.abs(cum_attr[-1] - captum_attr).max())

colors = ["#e15759", "#4e79a7", "#59a14f"]
labels = ["feat 0", "feat 1", "feat 2"]

# ---- static 2-panel figure --------------------------------------------
fig, (axg, axc) = plt.subplots(1, 2, figsize=(13, 5))
for i in range(3):
    axg.plot(alphas, integrand[:, i], color=colors[i], label=labels[i])
    axg.fill_between(alphas, integrand[:, i], alpha=0.12, color=colors[i])
axg.axhline(0, color="k", lw=0.8)
axg.set_xlabel("alpha  (baseline 0 to input 1)")
axg.set_ylabel("gradient x (input - baseline)")
axg.set_title("Integrand along the IG path\n(shaded AREA = attribution)")
axg.legend()

for i in range(3):
    axc.plot(alphas, cum_attr[:, i], color=colors[i], label=labels[i])
    axc.scatter([1], [captum_attr[i]], color=colors[i], zorder=5,
                marker="*", s=180, edgecolor="k")
axc.axhline(0, color="k", lw=0.8)
axc.set_xlabel("alpha")
axc.set_ylabel("running attribution")
axc.set_title("Integral accumulating, stars = captum IG\n(they land on the curves)")
axc.legend()
plt.tight_layout()
static_out = os.path.join(OUTPUT_DIR, "ig_path_static.png")
plt.savefig(static_out, dpi=120)
print("Saved:", static_out)

# ---- animated GIF: a dot sweeping alpha, integral filling in -----------
figA, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
for i in range(3):
    axL.plot(alphas, integrand[:, i], color=colors[i], alpha=0.35, label=labels[i])
axL.axhline(0, color="k", lw=0.8)
axL.set_xlabel("alpha")
axL.set_ylabel("gradient x (input - baseline)")
axL.set_title("Sweeping the path: shading the area")
axL.legend()
fills = [None, None, None]
vline = axL.axvline(0, color="gray", ls="--")

barpos = np.arange(3)
bars = axR.bar(barpos, [0, 0, 0], color=colors)
axR.set_ylim(min(captum_attr) - 0.3, max(0.2, max(captum_attr) + 0.3))
axR.axhline(0, color="k", lw=0.8)
axR.set_xticks(barpos)
axR.set_xticklabels(labels)
axR.set_title("Attribution accumulating")
txt = axR.text(0.5, 0.92, "", transform=axR.transAxes, ha="center")

FRAMES = 60


def update(frame):
    a_idx = int(frame / (FRAMES - 1) * (len(alphas) - 1))
    a = alphas[a_idx]
    vline.set_xdata([a, a])
    for i in range(3):
        if fills[i] is not None:
            fills[i].remove()
        fills[i] = axL.fill_between(alphas[:a_idx + 1], integrand[:a_idx + 1, i],
                                    alpha=0.25, color=colors[i])
        bars[i].set_height(cum_attr[a_idx, i])
    txt.set_text(f"alpha = {a:.2f}")
    return bars


anim = FuncAnimation(figA, update, frames=FRAMES, blit=False)
gif_out = os.path.join(OUTPUT_DIR, "ig_path.gif")
anim.save(gif_out, writer=PillowWriter(fps=15))
print("Saved:", gif_out)
