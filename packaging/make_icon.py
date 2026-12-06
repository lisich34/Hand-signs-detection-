"""Draws packaging/gesturecam.ico: an open palm in neon. Needs Pillow."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gesturecam.synthetic import hello_hand  # noqa: E402

SIZE = 1024
points = hello_hand()
low, high = points.min(axis=0), points.max(axis=0)
points = (points - (low + high) / 2) * (SIZE * 0.62 / (high - low).max()) + SIZE / 2
points = [tuple(int(v) for v in point) for point in points]

plate = np.zeros((SIZE, SIZE), np.uint8)
cv2.rectangle(plate, (200, 20), (824, 1004), 255, -1)
cv2.rectangle(plate, (20, 200), (1004, 824), 255, -1)
for corner in ((200, 200), (824, 200), (200, 824), (824, 824)):
    cv2.circle(plate, corner, 180, 255, -1)

image = np.full((SIZE, SIZE, 3), (58, 30, 44), np.uint8)
palm = [(0, 5), (5, 9), (9, 13), (13, 17), (17, 0)]
for a, b in palm:
    cv2.line(image, points[a], points[b], (225, 205, 235), 44, cv2.LINE_AA)
colors = [(80, 190, 255), (120, 255, 170), (255, 210, 100), (255, 140, 190), (150, 130, 255)]
for finger, color in enumerate(colors):
    chain = [0] if finger == 0 else []
    chain += range(1 + finger * 4, 5 + finger * 4)
    for a, b in zip(chain, chain[1:]):
        cv2.line(image, points[a], points[b], color, 58, cv2.LINE_AA)

rgba = np.dstack([image[:, :, ::-1], plate])
Image.fromarray(rgba).save(ROOT / "packaging" / "gesturecam.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
