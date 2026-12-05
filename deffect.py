
import torch
import torch.nn as nn

from matplotlib import pyplot as plt
from torchvision import transforms
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import warnings

from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')

from BiSeNet import *

class CCSSDataset(Dataset):

    def __init__(self, root_dirs, transform=None, target_size=(512, 512)):

        if isinstance(root_dirs, (str, Path)):
            root_dirs = [root_dirs]

        self.root_dirs = [Path(p) for p in root_dirs]
        self.transform = transform
        self.target_size = target_size

        self.image_paths = []
        self.mask_paths = []

        for root_dir in self.root_dirs:

            img_dir = root_dir / 'img'
            lbl_dir = root_dir / 'lbl'

            if not img_dir.exists():
                raise FileNotFoundError(f"Папка не найдена: {img_dir}")

            if not lbl_dir.exists():
                raise FileNotFoundError(f"Папка не найдена: {lbl_dir}")

            images = sorted([
                p for p in img_dir.iterdir()
                if p.is_file()
            ])

            labels = {
                p.stem: p for p in lbl_dir.iterdir()
                if p.is_file()
            }

            for img_path in images:

                mask_path = labels.get(img_path.stem)

                if mask_path is not None:

                    self.image_paths.append(img_path)
                    self.mask_paths.append(mask_path)

            print(
                f"{root_dir.name}: "
                f"найдено пар {len([p for p in images if p.stem in labels])}"
            )

        if len(self.image_paths) == 0:
            raise RuntimeError("Не найдено ни одной пары изображение-маска")

        print(f"Всего изображений: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        img = Image.open(img_path).convert('RGB')
        img = img.resize(self.target_size, Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0

        mask = Image.open(mask_path).convert('L')
        mask = mask.resize(self.target_size, Image.NEAREST)
        mask = np.array(mask, dtype=np.uint8)

        mask = (mask > 0).astype(np.int64)

        if self.transform:

            img_tensor = self.transform['image'](
                img
            )

            mask_tensor = torch.from_numpy(mask).long()

        else:

            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
            mask_tensor = torch.from_numpy(mask).long()

        return img_tensor, mask_tensor

def dice_loss(logits, targets, eps=1e-6):
    probs = torch.softmax(logits, dim=1)[:, 1]
    targets = targets.float()

    intersection = (probs * targets).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))

    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()

def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=50,
    lr=1e-3,
    device='cpu'
):

    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs
    )

    weights = torch.tensor([1.0, 3.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_val_iou = 0.0

    train_losses, val_losses, val_ious = [], [], []

    for epoch in range(num_epochs):

        model.train()
        train_loss = 0.0

        for images, masks in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{num_epochs} [Train]"
        ):

            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, masks) + dice_loss(outputs, masks)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            train_loss += loss.item()

        model.eval()

        val_loss = 0.0
        iou_scores = []

        with torch.no_grad():

            for images, masks in tqdm(
                val_loader,
                desc=f"Epoch {epoch + 1}/{num_epochs} [Val]"
            ):

                images, masks = images.to(device), masks.to(device)

                outputs = model(images)

                loss = criterion(outputs, masks)
                val_loss += loss.item()

                pred = torch.argmax(outputs, dim=1)

                cls = 1

                mask_cls = (masks == cls)
                pred_cls = (pred == cls)

                intersection = (mask_cls & pred_cls).sum().float()
                union = (mask_cls | pred_cls).sum().float()

                if union > 0:
                    iou_scores.append(
                        (intersection / union).item()
                    )

        scheduler.step()

        avg_train_loss = train_loss / len(train_loader)

        avg_val_loss = (
            val_loss / len(val_loader)
            if len(val_loader) > 0 else 0.0
        )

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

            torch.save(
                model.state_dict(),
                "bisenetv2_ccss_best.pth"
            )

            print("   Лучшая модель сохранена.")

    plot_training_results(
        train_losses=train_losses,
        val_losses=val_losses,
        val_ious=val_ious,
        save_path="training_results_ccss.png"
    )

    return model, train_losses, val_losses, val_ious

def plot_training_results(
    train_losses,
    val_losses,
    val_ious,
    save_path="training_results.png"
):

    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]

    ax1.plot(
        epochs,
        train_losses,
        'b-',
        label='Train Loss',
        linewidth=2,
        alpha=0.8
    )

    ax1.plot(
        epochs,
        val_losses,
        'r-',
        label='Val Loss',
        linewidth=2,
        alpha=0.8
    )

    ax1.set_xlabel('Эпоха', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Кривые потерь', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]

    ax2.plot(
        epochs,
        val_ious,
        'g-',
        label='Val mIoU (Crack)',
        linewidth=2,
        alpha=0.8
    )

    ax2.set_xlabel('Эпоха', fontsize=12)
    ax2.set_ylabel('mIoU', fontsize=12)
    ax2.set_title(
        'Точность сегментации трещин',
        fontsize=14,
        fontweight='bold'
    )

    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    data_dir = Path("./data/CCSS-DATA-V4-withVal/benchmarkingDatasets")

    train_transform = {
        'image': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    }

    train_dataset = CCSSDataset(
        root_dirs=[
            data_dir / "train" / "traditionalAugmentation-withPatch"
        ],
        transform=train_transform
    )

    val_dataset = CCSSDataset(
        root_dirs=data_dir / "validation",
        transform=train_transform
    )

    batch_size = 8 if device.type == 'mps' else 4

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    model = BiSeNetv2(num_classes=2)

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
