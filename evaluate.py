import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from csrnet_model import CSRNet
from dataset import ShanghaiTechPartADataset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned CSRNet on ShanghaiTech Part A")
    parser.add_argument("--img-dir", type=str, default="datasets/shanghai/part_A_final/test_data/images")
    parser.add_argument("--gt-dir", type=str, default="datasets/shanghai/part_A_final/test_data/ground_truth")
    parser.add_argument("--weights", type=str, default="models/CSRNet_SE.pth")
    parser.add_argument("--img-size", type=int, nargs=2, default=(512, 512))
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Fine-tuned weights not found: {args.weights}")

    dataset = ShanghaiTechPartADataset(
        img_dir=args.img_dir,
        gt_dir=args.gt_dir,
        img_size=tuple(args.img_size),
    )

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    model = CSRNet().to(device)
    state_dict = torch.load(args.weights, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    pred_counts = []
    gt_counts = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)

            # CSRNet predicts a density map; the crowd count is the sum of the map values.
            pred_count = outputs.squeeze().sum().item()
            gt_count = targets.squeeze().sum().item()

            pred_counts.append(pred_count)
            gt_counts.append(gt_count)

    pred_counts = np.array(pred_counts, dtype=np.float32)
    gt_counts = np.array(gt_counts, dtype=np.float32)

    mae = np.mean(np.abs(pred_counts - gt_counts))
    mse = np.mean((pred_counts - gt_counts) ** 2)

    rmse = np.sqrt(mse)

    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")


if __name__ == "__main__":
    main()
