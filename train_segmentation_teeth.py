import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp
from glob import glob
from tqdm import tqdm

# --- CONFIGURATION ---
DATA_DIR = "Dataset_Final"             # Your CROPPED data folder
IMAGES_DIR = os.path.join(DATA_DIR, "images")
MASKS_DIR = os.path.join(DATA_DIR, "masks")
MODEL_NAME = "teeth_unet.pth"          # Saving the TEETH model

IMG_SIZE = 512
BATCH_SIZE = 4
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAL_PERCENT = 0.1 # 10% of data for validation

# --- DATASET CLASS ---
class TeethDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_paths = glob(os.path.join(img_dir, "*"))
        self.mask_dir = mask_dir
        print(f"Total images found: {len(self.img_paths)}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        file_name = os.path.basename(img_path)
        
        # Load Image
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE)) / 255.0
        
        # Load Mask
        mask_path = os.path.join(self.mask_dir, file_name)
        if not os.path.exists(mask_path):
            # Try png if original was jpg
            name_no_ext = os.path.splitext(file_name)[0]
            mask_path = os.path.join(self.mask_dir, name_no_ext + ".png")

        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE)) / 255.0
            # Ensure Binary (Teeth are white, everything else black)
            mask[mask > 0.5] = 1.0
            mask[mask <= 0.5] = 0.0
        else:
            # Fallback (Shouldn't happen if data is clean)
            mask = np.zeros((IMG_SIZE, IMG_SIZE))

        # PyTorch needs (Channels, Height, Width)
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        return image, mask

# --- TRAINING FUNCTION ---
def train():
    print(f"--- Training {MODEL_NAME} on {DEVICE} ---")
    
    # 1. Load All Data
    full_dataset = TeethDataset(IMAGES_DIR, MASKS_DIR)
    
    # 2. CREATE VALIDATION SPLIT (The Magic Part)
    val_size = int(len(full_dataset) * VAL_PERCENT)
    train_size = len(full_dataset) - val_size
    
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    print(f"Training on {train_size} images. Validating on {val_size} images.")
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # 3. Setup Model
    model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    loss_fn = smp.losses.DiceLoss(mode='binary')
    
    # 4. Loop
    best_loss = 1.0
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        # Train Loop
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for images, masks in loop:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        # Validation Loop (Check performance without learning)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                logits = model(images)
                loss = loss_fn(logits, masks)
                val_loss += loss.item()
        
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        
        print(f"Done. Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")
        
        # Save if this is the best model so far
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), MODEL_NAME)
            print(f"--> Best Model Saved! ({avg_val:.4f})")

if __name__ == "__main__":
    train()