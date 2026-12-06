import os
import random
import sys
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CAMVID_DEFAULT_CLASSES = {
    "Animal": (64, 128, 64), "Archway": (192, 0, 128), "Bicyclist": (0, 128, 192),
    "Bridge": (0, 128, 64), "Building": (128, 0, 0), "Car": (64, 0, 128),
    "CartLuggagePram": (64, 0, 192), "Child": (192, 128, 64), "Column_Pole": (192, 192, 128),
    "Fence": (64, 64, 128), "LaneMkgsDriv": (128, 0, 192), "LaneMkgsNonDriv": (192, 0, 64),
    "Misc_Text": (128, 128, 64), "MotorcycleScooter": (192, 0, 192), "OtherMoving": (128, 64, 64),
    "ParkingBlock": (64, 192, 128), "Pedestrian": (64, 64, 0), "Road": (128, 64, 128),
    "RoadShoulder": (128, 128, 192), "Sidewalk": (0, 0, 192), "SignSymbol": (192, 128, 128),
    "Sky": (128, 128, 128), "SUVPickupTruck": (64, 128, 192), "TrafficCone": (0, 0, 64),
    "TrafficLight": (0, 64, 64), "Train": (192, 64, 128), "Tree": (128, 128, 0),
    "Truck_Bus": (192, 128, 192), "Tunnel": (64, 0, 64), "VegetationMisc": (192, 192, 0),
    "Void": (0, 0, 0), "Wall": (64, 192, 0),
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class CamVidDataset(Dataset):
    VOID_LABEL = 255
    ROAD_CLASSES = {"Road", "RoadShoulder"}
    LANE_CLASSES = {"LaneMkgsDriv", "LaneMkgsNonDriv"}

    def __init__(self, root_dir="data/CamVid", split="train", image_size=(360, 480),
                 num_classes_mode="3_classes", augment=False, transform=None, csv_path=None):
        super().__init__()
        # Tương thích nếu truyền transform ở tham số thứ 3 (như make_transform(256))
        if callable(image_size) and transform is None:
            transform = image_size
            image_size = (256, 256)

        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.num_classes_mode = num_classes_mode
        self.augment = augment
        self.transform = transform

        # Hỗ trợ đường dẫn linh hoạt cả dạng mới (root_dir='data/CamVid', split='train')
        # lẫn dạng cũ (img_dir='../data/train', mask_dir='../data/trainannot')
        if os.path.isdir(str(root_dir)) and isinstance(split, str) and os.path.isdir(split):
            self.image_dir = root_dir
            self.mask_dir = split
        else:
            candidates = [
                root_dir,
                os.path.join(root_dir, "CamVid"),
                os.path.join(os.path.dirname(root_dir), "CamVid"),
                "data/CamVid",
                "../data/CamVid",
            ]
            split_name = os.path.basename(split).replace("annot", "").replace("_labels", "")
            if not split_name or split_name not in ("train", "val", "test"):
                split_name = os.path.basename(root_dir)
            if split_name not in ("train", "val", "test"):
                split_name = "train"

            found = False
            for base in candidates:
                cand_img = os.path.join(base, split_name)
                for m_suffix in [f"{split_name}_labels", f"{split_name}annot", f"{split_name}_annot"]:
                    cand_msk = os.path.join(base, m_suffix)
                    if os.path.isdir(cand_img) and os.path.isdir(cand_msk):
                        self.image_dir = cand_img
                        self.mask_dir = cand_msk
                        found = True
                        break
                if found:
                    break

            if not found:
                self.image_dir = os.path.join(root_dir, split)
                self.mask_dir = os.path.join(root_dir, f"{split}_labels")

        self.class_rgb_dict = dict(CAMVID_DEFAULT_CLASSES)
        self.color_to_label = self._build_color_mapping()
        self.samples = self._collect_samples()
        if len(self.samples) == 0:
            raise RuntimeError(f"Không tìm thấy dữ liệu trong {self.image_dir} và {self.mask_dir}")

    def _build_color_mapping(self):
        mapping = {}
        if self.num_classes_mode == "3_classes":
            for name, rgb in self.class_rgb_dict.items():
                if name == "Void" or rgb == (0, 0, 0):
                    mapping[rgb] = self.VOID_LABEL
                elif name in self.ROAD_CLASSES:
                    mapping[rgb] = 1
                elif name in self.LANE_CLASSES:
                    mapping[rgb] = 2
                else:
                    mapping[rgb] = 0
            mapping[(0, 0, 0)] = self.VOID_LABEL
        else:
            idx = 0
            for name, rgb in self.class_rgb_dict.items():
                if name == "Void" or rgb == (0, 0, 0):
                    mapping[rgb] = self.VOID_LABEL
                else:
                    mapping[rgb] = idx
                    idx += 1
            mapping[(0, 0, 0)] = self.VOID_LABEL
        return mapping

    def _collect_samples(self):
        if not os.path.isdir(self.image_dir) or not os.path.isdir(self.mask_dir):
            return []
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        img_files = sorted([f for f in os.listdir(self.image_dir) if f.lower().endswith(exts)])
        samples = []
        for f in img_files:
            stem, ext = os.path.splitext(f)
            for cand in [f"{stem}_L{ext}", f"{stem}_L.png", f, f"{stem}.png"]:
                p = os.path.join(self.mask_dir, cand)
                if os.path.isfile(p):
                    samples.append((os.path.join(self.image_dir, f), p))
                    break
        return samples

    def rgb_to_mask(self, mask_rgb, image_np=None):
        raw_2d = mask_rgb if mask_rgb.ndim == 2 else mask_rgb[:, :, 0]
        if mask_rgb.max() <= 32 and (mask_rgb.ndim == 2 or np.array_equal(mask_rgb[:, :, 0], mask_rgb[:, :, 1])):
            h, w = raw_2d.shape
            if self.num_classes_mode == "3_classes":
                label_mask = np.zeros((h, w), dtype=np.int64)
                road_region = (raw_2d == 3)
                label_mask[road_region] = 1
                label_mask[raw_2d == 11] = self.VOID_LABEL
                if image_np is not None and np.any(road_region):
                    gray = 0.299 * image_np[:, :, 0] + 0.587 * image_np[:, :, 1] + 0.114 * image_np[:, :, 2]
                    rp = gray[road_region]
                    thresh = max(float(np.percentile(rp, 93)), float(rp.mean() + 1.15 * rp.std()))
                    label_mask[road_region & (gray >= thresh)] = 2
                return label_mask
            label_mask = raw_2d.astype(np.int64)
            label_mask[raw_2d == 11] = self.VOID_LABEL
            return label_mask

        h, w, _ = mask_rgb.shape
        default_val = 0 if self.num_classes_mode == "3_classes" else self.VOID_LABEL
        label_mask = np.full((h, w), fill_value=default_val, dtype=np.int64)
        for rgb, idx in self.color_to_label.items():
            m = (mask_rgb[:, :, 0] == rgb[0]) & (mask_rgb[:, :, 1] == rgb[1]) & (mask_rgb[:, :, 2] == rgb[2])
            label_mask[m] = idx
        return label_mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")

        if self.transform is not None:
            raw_mask = Image.open(mask_path)
            raw_mask_np = np.array(raw_mask)
            if raw_mask_np.ndim == 3:
                raw_mask_np = raw_mask_np[:, :, 0]
            return self.transform(image, raw_mask_np)

        image = TF.resize(image, list(self.image_size), interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, list(self.image_size), interpolation=InterpolationMode.NEAREST)

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            img_np_clean = np.array(image, dtype=np.uint8)
            if random.random() > 0.5:
                jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
                image = jitter(image)
        else:
            img_np_clean = np.array(image, dtype=np.uint8)

        mask_np = np.array(mask, dtype=np.uint8)
        label_mask = self.rgb_to_mask(mask_np, image_np=img_np_clean)

        img_t = TF.to_tensor(image).to(dtype=torch.float32)
        img_t = TF.normalize(img_t, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_t = torch.from_numpy(label_mask).to(dtype=torch.long)
        return img_t, mask_t

def create_dummy_camvid_data(root_dir="data/CamVid", split="train"):
    img_dir = os.path.join(root_dir, split)
    msk_dir = os.path.join(root_dir, f"{split}_labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)
