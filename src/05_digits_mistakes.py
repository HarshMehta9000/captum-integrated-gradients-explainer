"""05 - Explain the CNN's MISTAKES with Integrated Gradients (the aha moment).

For each misclassified test digit we attribute toward BOTH:
  - the predicted (wrong) class   -> red ink = "why it thought this"
  - the true class                -> what it should have used
plus a DIFFERENCE map (pred - true) -> the pixels that tipped it wrong.

Output: digits_mistakes.png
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
from captum.attr import IntegratedGradients

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(0)
np.random.seed(0)

digits = load_digits()
X = digits.images.astype(np.float32) / 16.0
y = digits.target.astype(np.int64)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
Xtr_t = torch.tensor(Xtr).unsqueeze(1)
ytr_t = torch.tensor(ytr)
Xte_t = torch.tensor(Xte).unsqueeze(1)
yte_t = torch.tensor(yte)


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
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
    logits = model(Xte_t)
    probs = F.softmax(logits, dim=1)
    preds = logits.argmax(1)

wrong = (preds != yte_t).nonzero(as_tuple=True)[0]
print(f"Misclassified {len(wrong)} / {len(yte_t)} test digits")

ig = IntegratedGradients(model)
baseline = torch.zeros(1, 1, 8, 8)

# the most confident wrong predictions make the clearest stories
conf_wrong = sorted(wrong.tolist(), key=lambda i: probs[i].max().item(), reverse=True)
show = conf_wrong[:5]

n = len(show)
fig, axes = plt.subplots(4, n, figsize=(2.3 * n, 8))
if n == 1:
    axes = axes.reshape(4, 1)
fig.suptitle("Why the CNN got it WRONG  (Integrated Gradients)", fontsize=14, weight="bold")
rows = ["input\n(true / pred)", "IG toward PRED\n(why it was fooled)",
        "IG toward TRUE\n(what it missed)", "PRED - TRUE\nthe tipping pixels"]

for col, idx in enumerate(show):
    img = Xte_t[idx:idx + 1]
    true = yte_t[idx].item()
    pred = preds[idx].item()
    p_pred = probs[idx, pred].item()
    p_true = probs[idx, true].item()

    a_pred = ig.attribute(img, baseline, target=pred).squeeze().detach().numpy()
    a_true = ig.attribute(img, baseline, target=true).squeeze().detach().numpy()
    diff = a_pred - a_true

    raw = img.squeeze().numpy()
    lim = max(np.abs(a_pred).max(), np.abs(a_true).max())
    dlim = np.abs(diff).max()

    axes[0, col].imshow(raw, cmap="gray")
    axes[0, col].set_title(f"true {true} -> pred {pred}\np(pred)={p_pred:.2f}  p(true)={p_true:.2f}",
                           fontsize=9)
    axes[1, col].imshow(a_pred, cmap="bwr", vmin=-lim, vmax=lim)
    axes[2, col].imshow(a_true, cmap="bwr", vmin=-lim, vmax=lim)
    axes[3, col].imshow(diff, cmap="PiYG", vmin=-dlim, vmax=dlim)
    for r in range(4):
        axes[r, col].set_xticks([])
        axes[r, col].set_yticks([])

for r, t in enumerate(rows):
    axes[r, 0].set_ylabel(t, fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(OUTPUT_DIR, "digits_mistakes.png")
plt.savefig(out, dpi=130)
print("Saved:", out)

print("\nMost confident mistakes:")
for idx in show:
    print(f"  true {yte_t[idx].item()}  predicted {preds[idx].item()}  "
          f"with {probs[idx].max().item() * 100:.0f}% confidence")
