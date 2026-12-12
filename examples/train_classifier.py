"""Train a small classifier end to end: data, model, loss, optimizer.

    python examples/train_classifier.py

Two interleaved spirals, an MLP, cross-entropy and Adam. This is torch
code; only the import differs.
"""

import numpy as np

import grilly as torch
import grilly.nn as nn
import grilly.nn.functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)

# 512 points on two spirals, labelled by spiral
n = 512
t = rng.uniform(0.25, 3 * np.pi, n)
labels = rng.integers(0, 2, n)
angle = t + np.pi * labels
points = np.stack([t * np.cos(angle), t * np.sin(angle)], axis=1) / (3 * np.pi)
points += rng.normal(0, 0.02, points.shape)

x = torch.from_numpy(points.astype(np.float32))    # copied to the GPU
y = torch.from_numpy(labels.astype(np.int64))

model = nn.Sequential(
    nn.Linear(2, 64), nn.GELU(),
    nn.Linear(64, 64), nn.GELU(),
    nn.Linear(64, 2),
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

for step in range(300):
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")

with torch.no_grad():
    accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
print(f"training accuracy {accuracy:.1%}")
assert accuracy > 0.95, accuracy

# grilly has no torch.save yet: a state_dict goes through numpy
np.savez("spirals.npz", **{k: v.detach().numpy() for k, v in model.state_dict().items()})
model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("spirals.npz").items()})
