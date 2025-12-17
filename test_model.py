import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

# --- CONFIGURATION ---
IMG_PATH = "Caries_Data_Cropped/images/724.png"  # <--- Your image
TEETH_MODEL_PATH = "teeth_unet.pth"              # Anatomy Model
CARIES_MODEL_PATH = "caries_detector.pth"        # Disease Model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_unet(path):
    if not os.path.exists(path):
        print(f"Error: Model not found at {path}")
        return None
    model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model

def test_clean_mask():
    if not os.path.exists(IMG_PATH):
        print("Error: Image not found.")
        return

    # 1. Load Models
    teeth_model = load_unet(TEETH_MODEL_PATH)
    caries_model = load_unet(CARIES_MODEL_PATH)
    
    if teeth_model is None or caries_model is None: return

    # 2. Prepare Input
    img_gray = cv2.imread(IMG_PATH, cv2.IMREAD_GRAYSCALE)
    h, w = img_gray.shape
    
    img_resized = cv2.resize(img_gray, (512, 512))
    t = torch.tensor(img_resized/255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # 3. Get Predictions
    with torch.no_grad():
        pred_teeth = teeth_model(t)
        mask_teeth = (torch.sigmoid(pred_teeth) > 0.5).float().cpu().numpy()[0][0]
        
        pred_caries = caries_model(t)
        mask_caries = (torch.sigmoid(pred_caries) > 0.5).float().cpu().numpy()[0][0]

    # Resize masks to original size
    mask_teeth = cv2.resize(mask_teeth, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
    mask_caries = cv2.resize(mask_caries, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)

    # --- 4. CREATE PURE MASK (No X-ray) ---
    # Start with a solid Black Background
    segmentation_map = np.zeros((h, w, 3), dtype=np.uint8) # (Height, Width, 3 Color Channels)

    # Paint Teeth WHITE [255, 255, 255]
    segmentation_map[mask_teeth == 1] = [255, 255, 255]

    # Paint Caries RED [255, 0, 0]
    # Important: We do this AFTER painting teeth, so Red covers White if they overlap
    segmentation_map[mask_caries == 1] = [255, 0, 0]

    # --- Display Side-by-Side ---
    plt.figure(figsize=(12, 6))
    
    # Show Original X-ray on Left
    plt.subplot(1, 2, 1)
    plt.imshow(img_gray, cmap='gray')
    plt.title("Original X-ray")
    plt.axis("off")

    # Show Clean Digital Map on Right
    plt.subplot(1, 2, 2)
    plt.imshow(segmentation_map)
    plt.title("AI Diagnosis Map")
    plt.axis("off")
    
    plt.show()

if __name__ == "__main__":
    test_clean_mask()