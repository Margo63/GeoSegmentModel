import torch
from matplotlib import pyplot as plt
from torchvision import transforms
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import warnings
from torch.utils.data import Dataset, DataLoader, random_split

warnings.filterwarnings('ignore')
from BiSeNet import *


class DeepGlobeDataset(Dataset):
    CLASS_NAMES = ['Urban', 'Agriculture', 'Rangeland', 'Forest', 'Water', 'Barren', 'Unknown']

    def __init__(self, root_dir, split='train', transform=None, target_size=(512, 512)):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.target_size = target_size

        metadata_path = self.root_dir / 'metadata.csv'
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata.csv не найден в {self.root_dir}")

        self.metadata = pd.read_csv(metadata_path)

        self.metadata = self.metadata[self.metadata['split'] == split]

        class_dict_path = self.root_dir / 'class_dict.csv'
        if class_dict_path.exists():
            self.class_df = pd.read_csv(class_dict_path)

    def _rgb_to_mask(self, rgb_mask):
        mask = np.zeros((rgb_mask.shape[0], rgb_mask.shape[1]), dtype=np.int64)

        for idx, row in self.class_df.iterrows():
            if row['name'] == 'Unknown':
                continue
            color = np.array([row['r'], row['g'], row['b']])
            mask_pixels = np.all(
                (rgb_mask >= color - 30) & (rgb_mask <= color + 30),
                axis=2
            )
            mask[mask_pixels] = idx

        return mask

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]

        img_path = self.root_dir / row['sat_image_path']
        mask_path = self.root_dir / row['mask_path'] if pd.notna(row.get('mask_path')) else None

        img = Image.open(img_path).convert('RGB')
        img = img.resize(self.target_size, Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0

        if mask_path is not None and mask_path.exists():
            mask = Image.open(mask_path)
            mask = mask.resize(self.target_size, Image.NEAREST)
            mask = np.array(mask, dtype=np.uint8)

            if len(mask.shape) == 3 and mask.shape[2] == 3:
                mask = self._rgb_to_mask(mask)
        else:
            mask = np.full((self.target_size[0], self.target_size[1]), 6, dtype=np.int64)

        if self.transform:
            img_tensor = self.transform['image'](img)
            mask_tensor = torch.from_numpy(mask).long()
        else:
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
            mask_tensor = torch.from_numpy(mask).long()

        return img_tensor, mask_tensor

def train_model(model, train_loader, val_loader, num_epochs=50, lr=1e-3, device='cpu'):
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=6)

    best_val_iou = 0.0
    train_losses, val_losses, val_ious = [], [], []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]"):
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        iou_scores = []

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Val]"):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)

                loss = criterion(outputs, masks)
                val_loss += loss.item()

                pred = torch.argmax(outputs, dim=1)
                for cls in range(6):
                    mask_cls = (masks == cls)
                    pred_cls = (pred == cls)
                    intersection = (mask_cls & pred_cls).sum().float()
                    union = (mask_cls | pred_cls).sum().float()
                    if union > 0:
                        iou_scores.append((intersection / union).item())

        scheduler.step()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        mean_iou = np.mean(iou_scores) if iou_scores else 0.0

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_ious.append(mean_iou)

        print(f"Epoch {epoch + 1}/{num_epochs}:")
        print(f"   Train Loss: {avg_train_loss:.4f}")
        print(f"   Val Loss: {avg_val_loss:.4f}")
        print(f"   mIoU: {mean_iou:.4f}")

        if mean_iou > best_val_iou:
            best_val_iou = mean_iou
            torch.save(model.state_dict(), "bisenetv2_deepglobe_best.pth")

    plot_training_results(
        train_losses=train_losses,
        val_losses=val_losses,
        val_ious=val_ious,
        save_path="training_results.png"
    )

    return model, train_losses, val_losses, val_ious


def plot_training_results(train_losses, val_losses, val_ious, save_path="training_results.png"):

    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax1 = axes[0]
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2, alpha=0.8)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2, alpha=0.8)

    ax1.set_xlabel('Эпоха', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Кривые потерь', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(epochs, val_ious, 'g-', label='Val mIoU', linewidth=2, alpha=0.8)

    ax2.set_xlabel('Эпоха', fontsize=12)
    ax2.set_ylabel('mIoU', fontsize=12)
    ax2.set_title('Точность на валидации (mIoU)', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)


    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data_dir = "./data/deepglobe"

    train_transform = {
        'image': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    }

    full_train_dataset = DeepGlobeDataset(data_dir, split='train', transform=train_transform)

    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    batch_size = 8 if device.type == 'mps' else 4
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    model = BiSeNetv2(num_classes=7)

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=25,
        lr=1e-3,
        device=device
    )


if __name__ == "__main__":
    main()