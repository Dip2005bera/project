# Underwater Image Enhancement and Restoration System

## Features
- Gray-world white balance to reduce color cast
- CLAHE on LAB luminance to improve local contrast
- Gamma correction for brightness adjustment
- Mild unsharp masking for edge/detail enhancement
- Streamlit interface for upload, preview, parameter tuning and download
- Optional PSNR/SSIM evaluation for paired reference images

## Setup
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create an environment (recommended): `python -m venv .venv`
4. Activate it.
5. Install packages: `pip install -r requirements.txt`
6. Run the interface: `streamlit run app.py`

## Dataset folders for evaluation
Place matched original and reference images with the same filenames:
data/raw/
data/reference/

Then run: `python evaluate.py`

The UIEB dataset has 890 raw/reference pairs and 60 challenging images. Follow the
dataset provider's academic-use and redistribution terms. EUVP contains paired
and unpaired image collections. Do not redistribute datasets unless their terms allow it.

## Important
This is a classical image-processing baseline, not a trained neural network and not
a guaranteed physical dehazing/restoration model. Results depend on the input image.
Use actual project images and measured metrics in the final submitted report.
