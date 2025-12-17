import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from sklearn.model_selection import KFold
import segmentation_models_pytorch as smp
from glob import glob
from tqdm import tqdm

# --- CONFIG ---
DATA_DIR = "Caries_Data_Cropped"
IMAGES = os.path.join(DATA_DIR, "images")
MASKS = os.path.join(DATA_DIR, "masks")
PRETRAINED = "teeth_unet.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Training Settings
FOLDS = 5               # Cross Validation FoldsEPOCHS_PER_FOLD = 20    
BATCH_SIZE = 4
POS_WEIGHT = 15.0       # Higher = More sensitive to cavities
HOLDOUT_PERCENT = 0.05  # 5% of data locked away for final testing

# Transforms
transforms = A.Compose([
    A.Resize(512, 512),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=20, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussianBlur(p=0.1),
    A.Normalize(mean=(0.5,), std=(0.5,)),
    ToTensorV2(),
])

class CariesDS(Dataset):
    def __init__(self, imgs, masks, tf):
        self.paths = sorted(glob(os.path.join(imgs, "*")))
        self.mask_dir = masks
        self.tf = tf

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img_p = self.paths[idx]
        name = os.path.splitext(os.path.basename(img_p))[0]
        mask_p = os.path.join(self.mask_dir, name + ".png")
        
        img = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
        if os.path.exists(mask_p):
            mask = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros_like(img)

        aug = self.tf(image=img, mask=mask)
        img_t = aug['image']
        mask_t = aug['mask'].float() / 255.0
        mask_t[mask_t > 0.5] = 1.0
        mask_t[mask_t <= 0.5] = 0.0
        
        return img_t, mask_t.unsqueeze(0)

def compute_iou(preds, labels, smooth=1e-6):
    preds = (torch.sigmoid(preds) > 0.5).float().view(-1)
    labels = labels.view(-1)
    intersection = (preds * labels).sum()
    union = preds.sum() + labels.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def train_kfold_with_holdout():
    print(f"--- Starting Pipeline with {HOLDOUT_PERCENT*100}% Holdout ---")
    
    # 1. Load ALL Data
    full_dataset = CariesDS(IMAGES, MASKS, transforms)
    total_len = len(full_dataset)
    
    # 2. Split: 5% Vault vs 95% Playground
    holdout_size = int(total_len * HOLDOUT_PERCENT)
    train_val_size = total_len - holdout_size
    
    # We use a fixed seed generator so the holdout is always the same files if you restart
    train_val_ds, holdout_ds = random_split(
        full_dataset, 
        [train_val_size, holdout_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Total Images: {total_len}")
    print(f" -> Training/CV Set: {train_val_size} images")
    print(f" -> Holdout Set (Locked): {holdout_size} images")
    
    # 3. K-Fold Cross Validation on the 95% Chunk
    kfold = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
    fold_results = []
    
    # We need indices relative to the subset, so we extract them
    # This is a bit tricky with Subset, so we iterate on the range of the subset length
    indices = np.arange(len(train_val_ds))

    for fold, (train_ids, val_ids) in enumerate(kfold.split(indices)):
        print(f"\n================ FOLD {fold+1}/{FOLDS} ================")
        
        # Split the Playground Data into Train/Val for this fold
        train_sub = Subset(train_val_ds, train_ids)
        val_sub = Subset(train_val_ds, val_ids)
        
        train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=BATCH_SIZE, shuffle=False)
        
        # Init Model
        model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
        if os.path.exists(PRETRAINED):
            model.load_state_dict(torch.load(PRETRAINED))
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        
        # Weighted Loss
        dice_fn = smp.losses.DiceLoss(mode='binary', from_logits=True)
        pos_weight = torch.tensor([POS_WEIGHT]).to(DEVICE)
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        best_val_iou = 0.0
        
        for epoch in range(EPOCHS_PER_FOLD):
            model.train()
            for x, y in tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch+1}"):
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                logits = model(x)
                loss = dice_fn(logits, y) + bce_fn(logits, y)
                loss.backward()
                optimizer.step()
            
            # Validation (On the Fold's validation chunk)
            model.eval()
            val_iou = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits = model(x)
                    val_iou += compute_iou(logits, y).item()
            
            avg_val_iou = val_iou / len(val_loader)
            if avg_val_iou > best_val_iou:
                best_val_iou = avg_val_iou
                torch.save(model.state_dict(), f"caries_fold_{fold}.pth")
        
        print(f"  --> Fold {fold+1} Best IoU: {best_val_iou:.4f}")
        fold_results.append(best_val_iou)

    # 4. Final Exam: Test on the Holdout Set
    print("\n================ FINAL HOLDOUT TEST ================")
    print("Testing the best model from Fold 0 on the 5% Holdout Set...")
    
    # Load best model from first fold (or you can ensemble them)
    best_model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(DEVICE)
    best_model.load_state_dict(torch.load("caries_fold_0.pth"))
    best_model.eval()
    
    holdout_loader = DataLoader(holdout_ds, batch_size=1, shuffle=False)
    holdout_iou = 0
    
    with torch.no_grad():
        for x, y in tqdm(holdout_loader, desc="Final Exam"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = best_model(x)
            holdout_iou += compute_iou(logits, y).item()
            
    print(f"\nFinal Score on unseen data: {holdout_iou/len(holdout_loader):.4f}")

if __name__ == "__main__":
    train_kfold_with_holdout()