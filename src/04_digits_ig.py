"""04 - Real model plus attribution heatmaps over images.

Train a small CNN on sklearn's 8x8 handwritten digits, then use Integrated
Gradients to ask, per pixel: "how much did this pixel push the model toward
its predicted digit?" We overlay that as a heatmap on the actual image, and
compare raw IG against SmoothGrad (NoiseTunnel).

Output: digits_ig.png
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from captum.attr import IntegratedGradients, NoiseTunnel

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(0)
np.random.seed(0)

# ---- data: 8x8 grayscale digits, pixel values 0..16 scaled to 0..1 -----
digits = load_digits()
X = digits.images.astype(np.float32) / 16.0
y = digits.target.astype(np.int64)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

Xtr_t = torch.tensor(Xtr).unsqueeze(1)
Xte_t = torch.tensor(Xte).unsqueeze(1)
ytr_t = torch.tensor(ytr)
yte_t = torch.tensor(yte)


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)        # 8x8 -> 4x4
        self.fc1 = nn.Linear(16 * 4 * 4, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


model = DigitCNN()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss()

model.train()
for epoch in range(15):
    perm = torch.randperm(len(Xtr_t))
    for i in range(0, len(perm), 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    acc = (model(Xte_t).argmax(1) == yte_t).float().mean().item()
print(f"Test accuracy: {acc:.3f}")

# ---- one correctly-classified example per digit 0..9 -------------------
ig = IntegratedGradients(model)
nt = NoiseTunnel(ig)   # SmoothGrad: average IG over noisy copies

chosen = []
with torch.no_grad():
    preds = model(Xte_t).argmax(1)
for d in range(10):
    cand = ((yte_t == d) & (preds == d)).nonzero(as_tuple=True)[0]
    if len(cand):
        chosen.append(cand[0].item())

fig, axes = plt.subplots(3, len(chosen), figsize=(1.6 * len(chosen), 5.2))
fig.suptitle("Integrated Gradients on a digit CNN  (test acc %.1f%%)" % (acc * 100),
             fontsize=14, weight="bold")
row_titles = ["input digit", "IG attribution", "SmoothGrad (NoiseTunnel)"]

for col, idx in enumerate(chosen):
    img = Xte_t[idx:idx + 1]
    label = yte_t[idx].item()
    baseline = torch.zeros_like(img)          # black image = baseline

    attr = ig.attribute(img, baseline, target=label).squeeze().detach().numpy()
    attr_nt = nt.attribute(img, baselines=baseline, target=label,
                           nt_type="smoothgrad", nt_samples=20,
                           stdevs=0.15).squeeze().detach().numpy()

    raw = img.squeeze().numpy()
    lim = np.abs(attr).max()
    lim_nt = np.abs(attr_nt).max()

    axes[0, col].imshow(raw, cmap="gray")
    axes[0, col].set_title(str(label), fontsize=11)
    axes[1, col].imshow(attr, cmap="bwr", vmin=-lim, vmax=lim)
    axes[2, col].imshow(attr_nt, cmap="bwr", vmin=-lim_nt, vmax=lim_nt)
    for r in range(3):
        axes[r, col].set_xticks([])
        axes[r, col].set_yticks([])

for r, t in enumerate(row_titles):
    axes[r, 0].set_ylabel(t, fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(OUTPUT_DIR, "digits_ig.png")
plt.savefig(out, dpi=130)
print("Saved:", out)
