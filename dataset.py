import csv
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["circle", "square", "triangle"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

class ShapesDataset(Dataset):
    def __init__(self, root="data"):
        self.root = Path(root)
        csv_path = self.root / "annotations.csv"
        if not csv_path.exists():
            raise FileNotFoundError("Dataset not found. Run: python generate_dataset.py")
        with csv_path.open(newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self.root / "images" / row["filename"]).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(CLASS_TO_ID[row["label"]], dtype=torch.long)
        box = torch.tensor([
            float(row["x_center"]), float(row["y_center"]),
            float(row["width"]), float(row["height"])
        ], dtype=torch.float32)
        return image, label, box
