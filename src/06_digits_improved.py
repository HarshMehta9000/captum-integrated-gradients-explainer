"""06 - Improved digit CNN (90:10 split + augmentation) and DYNAMIC IG visuals.

Changes vs script 04/05:
  - 90:10 train/test split (more training data)
  - augmentation: shifts + small rotations (5x more images)
  - bigger net + dropout, more epochs
This removes the confident mistakes found in script 05.

Outputs:
  improved_mistakes.png  - mistakes view on the stronger model (only if any remain)
  ig_image_path.gif      - the IG PATH animated ON a real digit (alpha sweep)
  ig_nsteps.gif          - attribution map sharpening as n_steps grows
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.ndimage import shift as ndshift, rotate as ndrotate
from captum.attr import IntegratedGradients

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(0)
np.random.seed(0)

# ---- data: 90:10 split (9 to 1) ----------------------------------------
digits = load_digits()
X = digits.images.astype(np.float32) / 16.0
y = digits.target.astype(np.int64)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.1, random_state=0, stratify=y)
print(f"Split 9:1  ->  train {len(Xtr)}  test {len(Xte)}")


# ---- augmentation: give it MORE data (shifts + small rotations) ---------
def augment(images, labels):
    aug_imgs, aug_lbls = [list(images)], [list(labels)]  # keep originals
    rng = np.random.RandomState(0)
    for _ in range(4):  # 4 extra augmented copies of the whole set
        batch = []
        for im in images:
            dx, dy = rng.randint(-1, 2), rng.randint(-1, 2)
            ang = rng.uniform(-12, 12)
            t = ndshift(im, (dy, dx), order=1, mode="constant", cval=0.0)
            t = ndrotate(t, ang, reshape=False, order=1, mode="constant", cval=0.0)
            batch.append(np.clip(t, 0, 1).astype(np.float32))
        aug_imgs.append(batch)
        aug_lbls.append(list(labels))
    return (np.array([im for grp in aug_imgs for im in grp]),
            np.array([lbl for grp in aug_lbls for lbl in grp]))


Xtr_aug, ytr_aug = augment(Xtr, ytr)
print(f"After augmentation: {len(Xtr_aug)} training images (was {len(Xtr)})")

Xtr_t = torch.tensor(Xtr_aug).unsqueeze(1)
ytr_t = torch.tensor(ytr_aug)
Xte_t = torch.tensor(Xte).unsqueeze(1)
yte_t = torch.tensor(yte)


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.25)
        self.fc1 = nn.Linear(32 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


model = DigitCNN()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss()

model.train()
for epoch in range(30):
    perm = torch.randperm(len(Xtr_t))
    for i in range(0, len(perm), 128):
        idx = perm[i:i + 128]
        opt.zero_grad()
        loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        opt.step()
model.eval()

with torch.no_grad():
    logits = model(Xte_t)
    probs = F.softmax(logits, 1)
    preds = logits.argmax(1)
acc = (preds == yte_t).float().mean().item()
wrong = (preds != yte_t).nonzero(as_tuple=True)[0]
print(f"\nIMPROVED test accuracy: {acc:.3f}   mistakes: {len(wrong)}/{len(yte_t)}")
print("(baseline model was 0.956, 16 mistakes on the 8:2 split)")

ig = IntegratedGradients(model)
baseline = torch.zeros(1, 1, 8, 8)

# ---- mistakes figure on improved model (only if any remain) ------------
if len(wrong) > 0:
    conf_wrong = sorted(wrong.tolist(), key=lambda i: probs[i].max().item(), reverse=True)
    show = conf_wrong[:min(5, len(conf_wrong))]
    n = len(show)
    fig, axes = plt.subplots(3, n, figsize=(2.3 * n, 6.4))
    if n == 1:
        axes = axes.reshape(3, 1)
    fig.suptitle(f"Remaining mistakes after improvement  (acc {acc * 100:.1f}%, {len(wrong)} wrong)",
                 fontsize=13, weight="bold")
    rows = ["input\n(true->pred)", "IG toward PRED", "PRED - TRUE diff"]
    for col, idx in enumerate(show):
        img = Xte_t[idx:idx + 1]
        true = yte_t[idx].item()
        pred = preds[idx].item()
        a_pred = ig.attribute(img, baseline, target=pred).squeeze().detach().numpy()
        a_true = ig.attribute(img, baseline, target=true).squeeze().detach().numpy()
        diff = a_pred - a_true
        lim = np.abs(a_pred).max()
        dlim = np.abs(diff).max()
        axes[0, col].imshow(img.squeeze().numpy(), cmap="gray")
        axes[0, col].set_title(f"{true}->{pred}\np={probs[idx].max():.2f}", fontsize=9)
        axes[1, col].imshow(a_pred, cmap="bwr", vmin=-lim, vmax=lim)
        axes[2, col].imshow(diff, cmap="PiYG", vmin=-dlim, vmax=dlim)
        for r in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
    for r, t in enumerate(rows):
        axes[r, 0].set_ylabel(t, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(OUTPUT_DIR, "improved_mistakes.png"), dpi=130)
    print("Saved improved_mistakes.png")
else:
    print("No mistakes to plot (perfect on this test set).")

# ---- choose a clear, confident, CORRECT digit for the animations -------
with torch.no_grad():
    correct = (preds == yte_t).nonzero(as_tuple=True)[0]
cand = [i.item() for i in correct if yte_t[i].item() == 3]
pick = max(cand, key=lambda i: probs[i].max().item()) if cand else correct[0].item()
img = Xte_t[pick:pick + 1]
label = yte_t[pick].item()
diff_img = (img - baseline)

# =========================================================================
# ANIMATION 1: IG path ON the image (alpha sweep)
# =========================================================================
alphas = np.linspace(0, 1, 50)
grad_maps, interp_imgs, cum_attr_maps = [], [], []
running = np.zeros((8, 8))
prev_integrand = None
for k, a in enumerate(alphas):
    x = (baseline + a * diff_img).clone().detach().requires_grad_(True)
    out = model(x)[0, label]
    out.backward()
    g = x.grad[0, 0].numpy()
    integrand = g * diff_img[0, 0].numpy()
    if prev_integrand is not None:
        running = running + (integrand + prev_integrand) / 2 * (alphas[k] - alphas[k - 1])
    prev_integrand = integrand
    grad_maps.append(g.copy())
    interp_imgs.append(x[0, 0].detach().numpy())
    cum_attr_maps.append(running.copy())

final_lim = np.abs(cum_attr_maps[-1]).max()
glim = np.max([np.abs(g).max() for g in grad_maps])

figA, ax = plt.subplots(1, 3, figsize=(10, 3.8))
figA.suptitle(f"Integrated Gradients PATH on a real digit  (class {label})", weight="bold")
im0 = ax[0].imshow(interp_imgs[0], cmap="gray", vmin=0, vmax=1)
im1 = ax[1].imshow(grad_maps[0], cmap="bwr", vmin=-glim, vmax=glim)
im2 = ax[2].imshow(cum_attr_maps[0], cmap="bwr", vmin=-final_lim, vmax=final_lim)
ax[0].set_title("interpolated input\nbaseline to image")
ax[1].set_title("gradient at this alpha")
ax[2].set_title("attribution accumulating")
for a_ in ax:
    a_.set_xticks([])
    a_.set_yticks([])
sup = figA.text(0.5, 0.02, "", ha="center")


def updateA(k):
    im0.set_data(interp_imgs[k])
    im1.set_data(grad_maps[k])
    im2.set_data(cum_attr_maps[k])
    sup.set_text(f"alpha = {alphas[k]:.2f}")
    return im0, im1, im2


animA = FuncAnimation(figA, updateA, frames=len(alphas), blit=False)
animA.save(os.path.join(OUTPUT_DIR, "ig_image_path.gif"), writer=PillowWriter(fps=12))
print("Saved ig_image_path.gif")

# =========================================================================
# ANIMATION 2: attribution map sharpening as n_steps grows
# =========================================================================
steps_seq = [1, 2, 3, 5, 8, 12, 20, 32, 50, 80, 128, 200]
attr_by_steps, deltas = [], []
for ns in steps_seq:
    a, d = ig.attribute(img, baseline, target=label, n_steps=ns,
                        return_convergence_delta=True)
    attr_by_steps.append(a.squeeze().detach().numpy())
    deltas.append(d.abs().max().item())
lim2 = np.abs(attr_by_steps[-1]).max()

figB, (bx0, bx1) = plt.subplots(1, 2, figsize=(8, 4))
figB.suptitle(f"Attribution stabilizes as n_steps grows  (class {label})", weight="bold")
bim = bx0.imshow(attr_by_steps[0], cmap="bwr", vmin=-lim2, vmax=lim2)
bx0.set_xticks([])
bx0.set_yticks([])
bx0.set_title("IG attribution map")
bx1.plot(steps_seq, deltas, "o-", color="#e15759")
bx1.set_xscale("log")
bx1.set_yscale("log")
bx1.set_xlabel("n_steps")
bx1.set_ylabel("max |convergence delta|")
bx1.set_title("error shrinking")
marker, = bx1.plot([steps_seq[0]], [deltas[0]], "o", ms=14, mfc="none", mec="k", mew=2)
cap = figB.text(0.27, 0.02, "", ha="center")


def updateB(k):
    bim.set_data(attr_by_steps[k])
    marker.set_data([steps_seq[k]], [deltas[k]])
    cap.set_text(f"n_steps = {steps_seq[k]}")
    return bim, marker


animB = FuncAnimation(figB, updateB, frames=len(steps_seq), blit=False)
animB.save(os.path.join(OUTPUT_DIR, "ig_nsteps.gif"), writer=PillowWriter(fps=2))
print("Saved ig_nsteps.gif")
