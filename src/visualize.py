"""把 YOLO 标签画到图像上，用于检查框与图标对齐。用法: python src/visualize.py <img_dir> <lbl_dir> <out_png> [n]"""
import os
import random
import sys

import cv2

img_dir, lbl_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 6
names = sorted(os.listdir(lbl_dir))[:n]
tiles = []
for nm in names:
    im = cv2.imread(os.path.join(img_dir, nm.replace(".txt", ".png")))
    for line in open(os.path.join(lbl_dir, nm), encoding="utf-8"):
        c, cx, cy, w, h = map(float, line.split())
        H, W = im.shape[:2]
        x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 1)
    crop = im[40:472, 40:472]
    crop = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    tiles.append(crop)
row1 = cv2.hconcat(tiles[:3])
row2 = cv2.hconcat(tiles[3:6]) if len(tiles) >= 6 else row1
cv2.imwrite(out, cv2.vconcat([row1, row2]))
print("saved", out)
