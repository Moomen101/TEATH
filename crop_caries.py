import os
import cv2
import torch
import numpy as np
from glob import glob
from tqdm import tqdm
import segmentation_models_pytorch as smp

# --- CONFIGURATION ---
MODEL_PATH = "jaw_unet.pth"             # Your trained Jaw Cropper
RAW_IMAGES = "Caries_Data/images"       # Your Disease Images
FULL_MASKS = "Caries_Data/labels"        # Your Disease Masks (from txt files)

# Output Folders
OUT_IMG = "Caries_Data_Cropped/images"
OUT_MASK = "Caries_Data_Cropped/masks"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def crop_caries():
    os.makedirs(OUT_IMG, exist_ok=True)
    os.makedirs(OUT_MASK, exist_ok=True)

    print("Loading Jaw Model...")
    model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
    except:
        print("Error: jaw_unet.pth not found! Train Model 1 first.")
        return
        
    model.eval()

    paths = glob(os.path.join(RAW_IMAGES, "*"))
    print(f"Cropping {len(paths)} disease images...")

    for p in tqdm(paths):
        name = os.path.basename(p)
        name_no_ext = os.path.splitext(name)[0]
        
        # Find matching mask (must handle .png vs .jpg mismatch)
        mask_path = os.path.join(FULL_MASKS, name_no_ext + ".png")
        
        if not os.path.exists(mask_path):
            # If no mask (Healthy image?), we still want to crop the image!
            # We create a fake black mask just for the cropping logic
            img_temp = cv2.imread(p)
            if img_temp is None: continue
            h, w = img_temp.shape[:2]
            mask_full = np.zeros((h, w), dtype=np.uint8)
        else:
            mask_full = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        img_full = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img_full is None: continue

        h, w = img_full.shape

        # 1. Predict Jaw Location
        inp = cv2.resize(img_full, (512, 512)) / 255.0
        t = torch.tensor(inp, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            pred = (torch.sigmoid(model(t)) > 0.5).float().cpu().numpy()[0][0]
        
        # 2. Scale up prediction
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        
        # 3. Find Bounding Box
        cnts, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            x, y, w_box, h_box = cv2.boundingRect(c)
            
            # Add padding
            pad = 50
            x = max(0, x - pad)
            y = max(0, y - pad)
            w_box = min(w - x, w_box + (pad * 2))
            h_box = min(h - y, h_box + (pad * 2))

            # 4. Crop Both
            crop_img = img_full[y:y+h_box, x:x+w_box]
            crop_mask = mask_full[y:y+h_box, x:x+w_box]

            # 5. Save
            cv2.imwrite(os.path.join(OUT_IMG, name_no_ext + ".png"), crop_img)
            cv2.imwrite(os.path.join(OUT_MASK, name_no_ext + ".png"), crop_mask)

    print("Done! Cleaned Caries Data is in 'Caries_Data_Cropped'")

if __name__ == "__main__":
    crop_caries()