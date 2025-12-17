import os
import cv2
import torch
import numpy as np
from glob import glob
from tqdm import tqdm
import segmentation_models_pytorch as smp

# --- CONFIGURATION ---
MODEL_PATH = "jaw_unet.pth"            # Must exist!
RAW_IMAGES = "Radiographs"             # Original X-rays
FULL_MASKS = "Segmentation/teeth_mask" # <--- PUT YOUR CLEAN MASKS FOLDER HERE
OUT_IMG = "Dataset_Final/images"
OUT_MASK = "Dataset_Final/masks"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def crop_dataset():
    os.makedirs(OUT_IMG, exist_ok=True)
    os.makedirs(OUT_MASK, exist_ok=True)

    print("Loading Jaw Model...")
    model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    paths = glob(os.path.join(RAW_IMAGES, "*"))
    print(f"Processing {len(paths)} images...")

    for p in tqdm(paths):
        name = os.path.basename(p)
        no_ext = os.path.splitext(name)[0]
        
        # Find matching mask
        mask_p = os.path.join(FULL_MASKS, name)
        if not os.path.exists(mask_p):
            mask_p = os.path.join(FULL_MASKS, no_ext + ".png")
        
        if not os.path.exists(mask_p): continue # Skip if no mask

        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None: continue

        h, w = img.shape

        # Predict Jaw Location
        inp = cv2.resize(img, (512, 512)) / 255.0
        t = torch.tensor(inp, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = (torch.sigmoid(model(t)) > 0.5).float().cpu().numpy()[0][0]
        
        # Scale prediction back up
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        
        # Find Bounding Box
        cnts, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            x, y, w_b, h_b = cv2.boundingRect(c)
            
            # Add padding
            pad = 50
            x, y = max(0, x-pad), max(0, y-pad)
            w_b, h_b = min(w-x, w_b+pad*2), min(h-y, h_b+pad*2)

            # Save Crops
            cv2.imwrite(os.path.join(OUT_IMG, no_ext+".png"), img[y:y+h_b, x:x+w_b])
            cv2.imwrite(os.path.join(OUT_MASK, no_ext+".png"), mask[y:y+h_b, x:x+w_b])

    print("Done! Cropped data is in 'Dataset_Final'")

if __name__ == "__main__":
    crop_dataset()