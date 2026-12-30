"""STEP 4: train the species + behaviour classifier on the animal crops.

CV ideas used here
- IMAGE CLASSIFICATION with a CNN (ResNet-50) or a VISION TRANSFORMER (ViT).
- TRANSFER LEARNING: the network starts from weights learned on IMAGENET
  (1.2M photos, 1000 classes), so it already knows edges, textures and shapes.
  We only adapt it to our 18 species, which needs far fewer images.
- MULTI-TASK LEARNING: one shared network ("backbone") with two output layers ("heads"):
    species head   -> softmax over 18 species        (one answer per crop)
    behaviour head -> 5 sigmoids, one per behaviour  (several can be true at once)
- DATA AUGMENTATION: random changes to training images that mimic camera-trap problems.
- CLASS IMBALANCE: rare species get a bigger weight in the loss.
- NIGHT / INFRARED: night crops are harder (grey, blurry, low contrast), so they are shown
  twice as often during training (weighted sampling) and day crops are made to look like
  infrared ones (greyscale + blur augmentation).

    python step4_train_classifier.py --model resnet50 --epochs 8          # CNN (default)
    python step4_train_classifier.py --model vit_small --epochs 8         # Vision Transformer, to compare

Saves runs/<name>/best.pt (the model + the list of species).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

import config

# Pretrained ImageNet models from the timm library
MODELS = {
    "resnet50": "resnet50.a1_in1k",                      # CNN with residual connections (ResNet)
    "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",   # Vision Transformer: 16x16 patches + self-attention
    "efficientnet_b0": "efficientnet_b0.ra_in1k",        # small, fast CNN
}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- data
def train_transforms(size):
    """DATA AUGMENTATION. Each training image is changed randomly every epoch:"""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.5, 1.0)),   # zoom in: like a partly visible animal
        transforms.RandomHorizontalFlip(),                      # animals walk both ways
        transforms.ColorJitter(0.5, 0.5, 0.3),                  # brightness / contrast / colour changes
        transforms.RandomGrayscale(p=0.3),                      # looks like a night infrared photo
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.2),   # night photos are often blurry
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),      # same scaling as ImageNet training
        transforms.RandomErasing(p=0.25),                       # hide a patch: like grass in front of the animal
    ])


def test_transforms(size):
    return transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CropDataset(Dataset):
    """Gives PyTorch one crop at a time: (image tensor, species number, behaviour targets, behaviour mask)."""

    def __init__(self, table, crop_folder, species_list, transform):
        self.table = table.reset_index(drop=True)
        self.crop_folder = Path(crop_folder)
        self.species_number = {name: i for i, name in enumerate(species_list)}
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        image = Image.open(self.crop_folder / row["crop"]).convert("RGB")
        species = self.species_number[row["species"]]
        votes = np.array([row[b] for b in config.BEHAVIOURS], dtype=np.float32)   # e.g. 0.62 = 62% said "standing"
        has_votes = ~np.isnan(votes)                                              # some photos have no behaviour votes
        return self.transform(image), species, np.nan_to_num(votes), has_votes.astype(np.float32)


# ---------------------------------------------------------------- model
class SpeciesBehaviourNet(nn.Module):
    """A pretrained backbone turns an image into a feature vector; two small heads read it."""

    def __init__(self, model_name, n_species, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(MODELS.get(model_name, model_name), pretrained=pretrained, num_classes=0)
        n_features = self.backbone.num_features              # 2048 for ResNet-50, 384 for ViT-small
        self.species_head = nn.Linear(n_features, n_species)
        self.behaviour_head = nn.Linear(n_features, len(config.BEHAVIOURS))

    def forward(self, images):
        features = self.backbone(images)
        return self.species_head(features), self.behaviour_head(features)


def load_trained_model(checkpoint_path, device="cpu"):
    """Load best.pt for prediction. Returns (model, info) where info has the species list."""
    info = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = SpeciesBehaviourNet(info["model_name"], len(info["species"]), pretrained=False)
    model.load_state_dict(info["weights"])
    return model.to(device).eval(), info


# ---------------------------------------------------------------- training
def behaviour_loss(logits, votes, has_votes):
    """Binary cross-entropy against the volunteers' vote fractions ("soft labels"),
    ignoring photos that have no behaviour votes."""
    loss = F.binary_cross_entropy_with_logits(logits, votes, reduction="none") * has_votes
    return loss.sum() / has_votes.sum().clamp(min=1)


def evaluate(model, loader, device):
    """Returns accuracy and macro-F1 (the average F1 over species, so rare species count equally)."""
    model.eval()
    true, predicted = [], []
    with torch.no_grad():
        for images, species, _, _ in loader:
            species_logits, _ = model(images.to(device))
            predicted += species_logits.argmax(1).cpu().tolist()
            true += species.tolist()
    true, predicted = np.array(true), np.array(predicted)
    return float((true == predicted).mean()), float(f1_score(true, predicted, average="macro"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50", help="resnet50 | vit_small | efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--name", default=None, help="folder name under runs/ (default: the model name)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--night-weight", type=float, default=2.0,
                        help="how much more often night / infrared crops are sampled (1 = no change)")
    parser.add_argument("--no-pretrained", action="store_true", help="only for offline tests")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    crop_folder = config.DATA_DIR / "crops"
    species_list = (config.DATA_DIR / "species.txt").read_text().split()
    crops = pd.read_csv(crop_folder / "crops.csv")
    train_table, val_table = crops[crops["split"] == "train"], crops[crops["split"] == "val"]
    print(f"{len(train_table)} training crops, {len(val_table)} validation crops, device = {device}")

    # WEIGHTED SAMPLING: each epoch draws night / infrared crops `night_weight` times as often as day crops.
    is_night = (train_table["time_of_day"] == "night") | (train_table["infrared"].astype(str) == "True")
    sample_weights = np.where(is_night, args.night_weight, 1.0)
    sampler = WeightedRandomSampler(sample_weights.tolist(), num_samples=len(train_table), replacement=True)
    print(f"{is_night.mean():.0%} of training crops are night / infrared")
    train_loader = DataLoader(CropDataset(train_table, crop_folder, species_list, train_transforms(args.img_size)),
                              batch_size=args.batch_size, sampler=sampler, num_workers=args.workers)
    val_loader = DataLoader(CropDataset(val_table, crop_folder, species_list, test_transforms(args.img_size)),
                            batch_size=args.batch_size, num_workers=args.workers)

    model = SpeciesBehaviourNet(args.model, len(species_list), pretrained=not args.no_pretrained).to(device)

    # CLASS WEIGHTS: species with few crops get a bigger weight (1 / sqrt(count)).
    counts = train_table["species"].value_counts().reindex(species_list).fillna(0).values + 1
    weights = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
    species_loss_fn = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device), label_smoothing=0.1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)  # learning rate goes down smoothly

    out_dir = config.RUNS_DIR / (args.name or args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1, history, first_epoch = -1.0, [], 1
    # RESUME: after every epoch we save last.pt (model + optimizer + schedule). If a SLURM job hit its
    # time limit, running the same command again continues from the next epoch instead of starting over.
    last_file = out_dir / "last.pt"
    if last_file.exists():
        last = torch.load(last_file, map_location=device, weights_only=False)
        model.load_state_dict(last["weights"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        best_f1, history, first_epoch = last["best_f1"], last["history"], last["epoch"] + 1
        print(f"resuming after epoch {last['epoch']} (best macro-F1 so far {best_f1:.3f})")
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        start, total_loss = time.time(), 0.0
        for images, species, votes, has_votes in train_loader:
            images, species = images.to(device), species.to(device)
            votes, has_votes = votes.to(device), has_votes.to(device)
            # MIXED PRECISION: on the GPU the forward pass uses 16-bit numbers (bfloat16), which needs
            # about half the memory and runs faster. Weights and their updates stay 32-bit.
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                species_logits, behaviour_logits = model(images)
            species_logits, behaviour_logits = species_logits.float(), behaviour_logits.float()
            # total loss = species loss + half of the behaviour loss
            loss = species_loss_fn(species_logits, species) + 0.5 * behaviour_loss(behaviour_logits, votes, has_votes)
            optimizer.zero_grad()
            loss.backward()          # backpropagation
            optimizer.step()         # update the weights
            total_loss += loss.item()
        scheduler.step()

        accuracy, macro_f1 = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": total_loss / len(train_loader), "val_accuracy": accuracy,
                        "val_macro_f1": macro_f1, "seconds": round(time.time() - start)})
        print(history[-1])
        if macro_f1 > best_f1:   # keep the best epoch
            best_f1 = macro_f1
            torch.save({"weights": model.state_dict(), "model_name": args.model, "species": species_list,
                        "img_size": args.img_size, "epoch": epoch, "val_macro_f1": macro_f1}, out_dir / "best.pt")
        torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_f1": best_f1, "history": history},
                   last_file)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)   # history.csv = training finished
    last_file.unlink()                                                     # last.pt is only needed to resume
    print(f"best validation macro-F1 = {best_f1:.3f}, model saved to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
