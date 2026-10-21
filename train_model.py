"""
Fine-tune pretrained CSRNet on custom dataset.
This script loads pretrained weights and continues training on your data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os

from dataset import CrowdDataset
from csrnet_model import CSRNet


def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset
    dataset = CrowdDataset(
        "datasets/sample/images",
        "datasets/sample/ground_truth"
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)

    
    model = CSRNet().to(device)
    pretrained_path = "models/CSRNet.pth"

    if os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded pretrained weights from {pretrained_path}")
    else:
        print(f"Warning: {pretrained_path} not found. Starting from scratch.")

    model.train()

    # Loss & Optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-6)

    # Fine-tune for N epochs
    num_epochs = 5
    print(f"Starting training for {num_epochs} epochs...")
    print(f"Batch size: 1")
    print(f"Total batches per epoch: {len(loader)}")

    try:
        for epoch in range(num_epochs):
            total_loss = 0
            batch_count = 0

            for i, (img, density) in enumerate(loader):
                batch_count += 1
                if batch_count % 5 == 0:
                    print(f"  Processing batch {batch_count}/{len(loader)}...")

                img = img.to(device)
                density = density.to(device)

                output = model(img)
                loss = criterion(output, density)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}")
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return

    # Save fine-tuned model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/CSRNett.pth")
    print("\nFine-tuned model saved to models/CSRNett.pth")


if __name__ == "__main__":
    main()

