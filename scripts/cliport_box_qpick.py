from pathlib import Path
import sys

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/home/lain/robosuite_ws/dual_recovery')
SCENE = ROOT / 'scripts/cruzr_sim/scenes/box_workpiece.xml'
OUT = ROOT / 'results'
SIZE = 192


class PickAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 24, 5, padding=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


def render(model, data, renderer, x, y, yaw):
    data.qpos[:7] = [x, y, 0.62, 1, 0, 0, 0]
    data.qpos[3] = np.cos(yaw / 2)
    data.qpos[6] = np.sin(yaw / 2)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.azimuth = 0
    cam.elevation = -90
    cam.distance = 1.25
    cam.lookat[:] = [0, 0, 0.60]
    renderer.update_scene(data, cam)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, cam)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    yellow = (rgb[..., 0] > 90) & (rgb[..., 1] > 55) & (rgb[..., 0] > 1.35 * rgb[..., 2])
    return rgb, depth, yellow


def target(mask):
    return mask.astype(np.float32)


def input_tensor(rgb, depth):
    d = np.clip(depth, np.percentile(depth, 2), np.percentile(depth, 98))
    d = (d - d.mean()) / (d.std() + 1e-6)
    x = np.concatenate([rgb.astype(np.float32) / 255, d[..., None]], axis=2)
    return torch.from_numpy(x.transpose(2, 0, 1))


torch.manual_seed(7)
np.random.seed(7)
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
samples = []
for _ in range(96):
    rgb, depth, mask = render(model, data, renderer,
                              np.random.uniform(-0.08, 0.08),
                              np.random.uniform(-0.08, 0.08),
                              np.random.uniform(-0.35, 0.35))
    samples.append((input_tensor(rgb, depth), torch.from_numpy(target(mask))[None]))

net = PickAttention()
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for step in range(300):
    ids = np.random.randint(0, len(samples), 8)
    x = torch.stack([samples[i][0] for i in ids])
    y = torch.stack([samples[i][1] for i in ids])
    logits = net(x)
    loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(35.0))
    opt.zero_grad(); loss.backward(); opt.step()

torch.save(net.state_dict(), OUT / 'cliport_box_pick_attention.pt')
rgb, depth, mask = render(model, data, renderer, 0, 0, 0)
with torch.no_grad():
    q = torch.sigmoid(net(input_tensor(rgb, depth)[None]))[0, 0].numpy()
q = (q - q.min()) / (q.max() - q.min() + 1e-6)

# Verify that the strongest response on each image half lies on a grasp lug.
peaks = []
for lo, hi in ((0, SIZE // 2), (SIZE // 2, SIZE)):
    local = q[:, lo:hi]
    py, px = np.unravel_index(local.argmax(), local.shape)
    px += lo
    peaks.append((px, py, bool(mask[py, px]), float(q[py, px])))
assert all(p[2] for p in peaks), peaks

heat = np.stack([q, np.clip(1 - np.abs(2 * q - 1), 0, 1), 1 - q], axis=-1)
alpha = (0.78 * q ** 1.8)[..., None]
overlay = (rgb * (1 - alpha) + heat * 255 * alpha).astype(np.uint8)
for px, py, _, _ in peaks:
    overlay[max(0, py-2):py+3, max(0, px-2):px+3] = [255, 255, 255]

Image.fromarray(rgb).resize((768, 768)).save(OUT / 'cliport_box_rgb.png')
Image.fromarray((255 * (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)).astype(np.uint8)).resize((768, 768)).save(OUT / 'cliport_box_depth.png')
Image.fromarray((q * 255).astype(np.uint8)).resize((768, 768)).save(OUT / 'cliport_box_qpick_raw.png')
Image.fromarray(overlay).resize((768, 768)).save(OUT / 'cliport_box_qpick_overlay.png')
renderer.close()
print('peaks:', peaks)
print(OUT / 'cliport_box_qpick_overlay.png')
