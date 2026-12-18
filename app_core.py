import cv2
import numpy as np

def gray_world_white_balance(img):
    x = img.astype(np.float32)
    means = x.mean(axis=(0, 1))
    target = float(means.mean())
    scale = target / (means + 1e-6)
    return np.clip(x * scale.reshape(1, 1, 3), 0, 255).astype(np.uint8)

def enhance_underwater(img_bgr, clip_limit=2.0, tile_grid=8, gamma=0.9,
                       sharpen_amount=0.35):
    balanced = gray_world_white_balance(img_bgr)
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                            tileGridSize=(int(tile_grid), int(tile_grid)))
    l2 = clahe.apply(l)
    contrast = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)
    lut = np.array([np.clip(((i / 255.0) ** max(gamma, 0.05)) * 255,
                            0, 255) for i in range(256)], dtype=np.uint8)
    corrected = cv2.LUT(contrast, lut)
    blur = cv2.GaussianBlur(corrected, (0, 0), 1.2)
    return np.clip(cv2.addWeighted(corrected, 1 + sharpen_amount,
                                   blur, -sharpen_amount, 0), 0, 255).astype(np.uint8)
