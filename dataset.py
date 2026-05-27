import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import scipy.io as sio
import numpy as np
from scipy.ndimage import gaussian_filter


class CrowdDataset(Dataset):

    def __init__(self, img_dir, gt_dir, img_size=(512, 512), density_scale=8):

        self.img_dir = img_dir
        self.gt_dir = gt_dir
        self.images = os.listdir(img_dir)

        self.img_size = img_size
        self.density_scale = density_scale  # CSRNet typically uses /8

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_name = self.images[idx]

        # -------------------------
        # Load image
        # -------------------------
        img_path = os.path.join(self.img_dir, img_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 🔥 FIX 1: Resize image (CRITICAL for DataLoader)
        img = cv2.resize(img, self.img_size)

        h, w = self.img_size

        # -------------------------
        # Load ground truth (.mat)
        # -------------------------
        gt_path = os.path.join(
            self.gt_dir,
            "GT_" + img_name.replace(".jpg", ".mat")
        )

        mat = sio.loadmat(gt_path)

        # Extract head points
        points = mat["image_info"][0][0][0][0][0]

        # -------------------------
        # Create density map
        # -------------------------
        density = np.zeros((h, w), dtype=np.float32)

        for p in points:
            x = min(int(p[0]), w - 1)
            y = min(int(p[1]), h - 1)
            density[y, x] += 1

        # Gaussian smoothing (key CSRNet step)
        density = gaussian_filter(density, sigma=4)

        # -------------------------
        # 🔥 FIX 2: Downsample properly
        # -------------------------
        ds_h, ds_w = h // self.density_scale, w // self.density_scale

        density = cv2.resize(density, (ds_w, ds_h))

        # Preserve total count (VERY IMPORTANT)
        density = density * (self.density_scale ** 2)

        # -------------------------
        # Convert to tensors
        # -------------------------
        img = self.transform(img)
        density = torch.from_numpy(density).float().unsqueeze(0)

        return img, density