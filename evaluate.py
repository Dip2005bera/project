"""
Evaluate enhanced images against paired reference images.
Expected folders:
  data/raw/        original underwater images
  data/reference/  corresponding reference images
Run: python evaluate.py
"""
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from app_core import enhance_underwater

RAW_DIR = Path("data/raw")
REF_DIR = Path("data/reference")
OUT_DIR = Path("outputs/evaluated")
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []
for raw_path in sorted(RAW_DIR.iterdir()):
    if raw_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
        continue
    ref_path = REF_DIR / raw_path.name
    if not ref_path.exists():
        print(f"Skipping {raw_path.name}: matching reference not found")
        continue

    raw = cv2.imread(str(raw_path))
    ref = cv2.imread(str(ref_path))
    if raw is None or ref is None:
        print(f"Skipping unreadable pair: {raw_path.name}")
        continue

    enhanced = enhance_underwater(raw)
    h, w = ref.shape[:2]
    enhanced = cv2.resize(enhanced, (w, h), interpolation=cv2.INTER_AREA)
    ref_rgb = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    out_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)

    psnr = peak_signal_noise_ratio(ref_rgb, out_rgb, data_range=255)
    ssim = structural_similarity(ref_rgb, out_rgb, channel_axis=2, data_range=255)
    rows.append((raw_path.name, psnr, ssim))
    cv2.imwrite(str(OUT_DIR / raw_path.name), enhanced)

if rows:
    print("filename,PSNR_dB,SSIM")
    for name, psnr, ssim in rows:
        print(f"{name},{psnr:.3f},{ssim:.4f}")
    print(f"Mean PSNR: {np.mean([r[1] for r in rows]):.3f} dB")
    print(f"Mean SSIM: {np.mean([r[2] for r in rows]):.4f}")
else:
    print("No matching image pairs were evaluated.")
