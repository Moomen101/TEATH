import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from glob import glob
from tqdm import tqdm

# --- CONFIGURATION (CHANGE THESE BEFORE RUNNING) ---
DATA_DIR = "./" 
IMAGES_DIR = "Radiographs"             # Folder with X-rays
MASKS_DIR = "Segmentation/maxillomandibular"  # Folder with MASKS
MODEL_NAME = "jaw_unet.pth"            # Output name (jaw_unet.pth OR teeth_unet.pth)

IMG_SIZE = 512
BATCH_SIZE = 4
EPOCHS = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class SimpleDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_paths = glob(os.path.join(img_dir, "*"))
        self.mask_dir = mask_dir

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        file_name = os.path.basename(img_path)
        
        # Load Image
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE)) / 255.0
        
        # Load Mask (Try different extensions)
        mask_path = os.path.join(self.mask_dir, file_name)
        if not os.path.exists(mask_path):
            name_no_ext = os.path.splitext(file_name)[0]
            for ext in [".png", ".jpg", ".bmp", ".tif"]:
                if os.path.exists(os.path.join(self.mask_dir, name_no_ext + ext)):
                    mask_path = os.path.join(self.mask_dir, name_no_ext + ext)
                    break
        
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE)) / 255.0
            mask[mask > 0.5] = 1.0 # Binary Mask
            mask[mask <= 0.5] = 0.0
        else:
            mask = np.zeros((IMG_SIZE, IMG_SIZE))

        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        return image, mask

def train():
    print(f"--- Training {MODEL_NAME} ---")
    dataset = SimpleDataset(IMAGES_DIR, MASKS_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    loss_fn = smp.losses.DiceLoss(mode='binary')

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for images, masks in tqdm(loader, desc=f"Epoch {epoch+1}"):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Loss: {epoch_loss/len(loader):.4f}")

    torch.save(model.state_dict(), MODEL_NAME)
    print(f"Saved {MODEL_NAME}!")

if __name__ == "__main__":
    train()