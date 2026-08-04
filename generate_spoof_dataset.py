import os
import cv2
import numpy as np
import random

LIVE_DIR = "data/live"
SPOOF_DIR = "data/spoof"

os.makedirs(SPOOF_DIR, exist_ok=True)

def add_glare(img):
    h, w = img.shape[:2]
    overlay = img.copy()

    center = (random.randint(0, w), random.randint(0, h))
    radius = random.randint(40, 120)

    cv2.circle(overlay, center, radius, (255,255,255), -1)

    alpha = 0.25
    return cv2.addWeighted(overlay, alpha, img, 1-alpha, 0)

def add_noise(img):
    noise = np.random.normal(0, 12, img.shape).astype(np.uint8)
    return cv2.add(img, noise)

def perspective(img):
    h, w = img.shape[:2]

    pts1 = np.float32([
        [0,0],
        [w,0],
        [0,h],
        [w,h]
    ])

    shift = 15

    pts2 = np.float32([
        [random.randint(0,shift), random.randint(0,shift)],
        [w-random.randint(0,shift), random.randint(0,shift)],
        [random.randint(0,shift), h-random.randint(0,shift)],
        [w-random.randint(0,shift), h-random.randint(0,shift)]
    ])

    M = cv2.getPerspectiveTransform(pts1, pts2)

    return cv2.warpPerspective(img, M, (w,h))

count = 0

for file in os.listdir(LIVE_DIR):

    path = os.path.join(LIVE_DIR, file)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.GaussianBlur(img, (7,7), 0)

    img = add_glare(img)

    img = add_noise(img)

    img = perspective(img)

    img = cv2.convertScaleAbs(img, alpha=0.8, beta=25)

    save_path = os.path.join(SPOOF_DIR, file)

    cv2.imwrite(save_path, img)

    count += 1

print(f"Generated {count} spoof images.")