import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
from typing import Tuple, Optional
from csrnet_model import CSRNet

class CrowdDensityEstimator:
    """
    Main class for crowd density estimation from video frames.
    """

    def __init__(self, device: str = 'cpu', model_path: Optional[str] = None):
        """
        Initialize the crowd density estimator with CSRNet.
        """
        # Set device
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        # Initialize CSRNet
        self.model = CSRNet()
        if model_path and os.path.exists(model_path):
            # Load weights with strict=False to avoid missing/unexpected keys error
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
            print(f"Loaded CSRNet weights from {model_path} (strict=False)")
        else:
            print("Warning: No model weights found, using untrained CSRNet!")

        self.model.to(self.device)
        self.model.eval()
        print(f"CSRNet model ready on device: {self.device}")

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """
        Preprocess a video frame for the model.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (640, 480))
        pil_image = Image.fromarray(frame_resized)
        tensor = self.transform(pil_image).unsqueeze(0)
        return tensor.to(self.device)

    def estimate_density(self, frame: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Estimate crowd density for a single frame.
        """
        with torch.no_grad():
            input_tensor = self.preprocess_frame(frame)
            density_map = self.model(input_tensor)
            count = int(round(density_map.sum().item()))  # ← Now returns int (e.g., 57)
            density_map_np = density_map.squeeze().cpu().numpy()
            h, w = frame.shape[:2]
            density_map_resized = cv2.resize(density_map_np, (w, h))
            return count, density_map_resized

    def visualize_density(self, frame: np.ndarray, density_map: np.ndarray, count: float) -> np.ndarray:
        """
        Overlay density heatmap and count on frame.
        """
        # Get frame dimensions
        h, w = frame.shape[:2]
        
        # Ensure density_map matches frame dimensions exactly
        if density_map.shape != (h, w):
            density_map_resized = cv2.resize(density_map, (w, h))
        else:
            density_map_resized = density_map
        
        # Apply light Gaussian blur to smooth out sharp peaks (suppress isolated red spots)
        density_map_resized = cv2.GaussianBlur(density_map_resized, (5, 5), 0)
        
        # Debug: Print min/max values
        print(f"[DEBUG] Density map - min: {density_map_resized.min():.4f}, max: {density_map_resized.max():.4f}")
        
        # Proper normalization: subtract min, divide by range, scale to 0-255
        density_min = density_map_resized.min()
        density_max = density_map_resized.max()
        density_normalized = (density_map_resized - density_min) / (density_max - density_min + 1e-5)
        
        # Apply gamma correction for better contrast (highlight dense regions)
        density_normalized = np.power(density_normalized, 0.5)
        
        # Scale to 0-255
        density_uint8 = (density_normalized * 255).astype(np.uint8)
        
        # Apply JET colormap
        heatmap = cv2.applyColorMap(density_uint8, cv2.COLORMAP_JET)
        
        # Overlay on original frame
        overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
        
        # Display count
        cv2.putText(overlay, f"Count: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return overlay

    def classify_regions(self, density_map: np.ndarray) -> Tuple[list, list]:
        """
        Divide density_map into 3x3 grid and classify regions.
        
        Returns:
            region_means: List of 9 mean density values per region
            region_labels: List of 9 labels ('FREE', 'MODERATE', 'CONGESTED')
        """
        h, w = density_map.shape
        cell_h, cell_w = h // 3, w // 3
        
        region_means = []
        region_labels = []
        
        # Divide into 3x3 grid and compute mean density per region
        for i in range(3):
            for j in range(3):
                region = density_map[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                mean_density = region.mean()
                region_means.append(mean_density)
        
        # Normalize relative to max region value
        max_density = max(region_means) + 1e-5
        normalized_means = [m / max_density for m in region_means]
        
        # Classify: FREE (<0.33), MODERATE (0.33-0.66), CONGESTED (>0.66)
        for norm_val in normalized_means:
            if norm_val < 0.33:
                region_labels.append('FREE')
            elif norm_val < 0.66:
                region_labels.append('MODERATE')
            else:
                region_labels.append('CONGESTED')
        
        return region_means, region_labels

    def draw_region_grid(self, frame: np.ndarray, region_labels: list) -> np.ndarray:
        h, w = frame.shape[:2]
        cell_h, cell_w = h // 3, w // 3

        color_map = {
            'FREE': (0, 255, 0),        # Green
            'MODERATE': (0, 255, 255),  # Yellow
            'CONGESTED': (0, 0, 255)    # Red
        }

        frame_copy = frame.copy()
        idx = 0

        for i in range(3):
            for j in range(3):
                x1, y1 = j * cell_w, i * cell_h
                x2, y2 = (j + 1) * cell_w, (i + 1) * cell_h

                label = region_labels[idx]
                color = color_map[label]

                # Draw grid box
                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)

                # Draw background for text (for visibility)
                cv2.rectangle(frame_copy, (x1, y1), (x1 + 120, y1 + 35), (0, 0, 0), -1)

                # Put label
                cv2.putText(frame_copy, label,
                            (x1 + 5, y1 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)

                idx += 1

        return frame_copy

    def process_video(self, video_path: str, output_path: Optional[str] = None,
                      show_preview: bool = True, frame_skip: int = 1) -> dict:
        """
        Process video file and estimate density.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        counts = []
        frame_count = 0
        processed_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_skip == 0:
                count, density_map = self.estimate_density(frame)
                counts.append(count)

                # Step 1: Heatmap
                vis_frame = self.visualize_density(frame, density_map, count)

                # Step 2: Classification
                _, region_labels = self.classify_regions(density_map)

                # Step 3: Draw grid + labels
                vis_frame = self.draw_region_grid(vis_frame, region_labels)
                
                if writer:
                    writer.write(vis_frame)
                if show_preview:
                    display_frame = cv2.resize(vis_frame, (1000, 700))
                    cv2.imshow('Crowd Density Estimation', display_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"Processed {processed_count} frames...")

            frame_count += 1

        cap.release()
        if writer:
            writer.release()
        if show_preview:
            cv2.destroyAllWindows()

        stats = {
            'total_frames': total_frames,
            'processed_frames': processed_count,
            'avg_count': np.mean(counts) if counts else 0,
            'max_count': np.max(counts) if counts else 0,
            'min_count': np.min(counts) if counts else 0,
            'std_count': np.std(counts) if counts else 0
        }
        print(f"\nAverage: {stats['avg_count']:.2f}, Max: {stats['max_count']:.2f}, Min: {stats['min_count']:.2f}")
        return stats

    def process_image(self, image_path: str, output_path: Optional[str] = None) -> Tuple[float, np.ndarray]:
        """
        Process single image.
        """
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not load image: {image_path}")
        count, density_map = self.estimate_density(frame)
        if output_path:
            vis_frame = self.visualize_density(frame, density_map, count)
            cv2.imwrite(output_path, vis_frame)
            print(f"Output saved to: {output_path}")
        return count, density_map

# ---------------- Main ----------------
def main():
    import argparse
    import sys

    class CustomArgumentParser(argparse.ArgumentParser):
        def error(self, message):
            self.print_help()
            print(f"\nError: {message}")
            sys.exit(1)

    parser = CustomArgumentParser(description='Crowd Density Estimation')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--model', type=str, default="models/CSRNet.pth")
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu','cuda'])
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--frame-skip', type=int, default=1)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        sys.exit(1)

    estimator = CrowdDensityEstimator(device=args.device, model_path=args.model)

    input_ext = os.path.splitext(args.input)[1].lower()
    if input_ext in ['.jpg','.jpeg','.png','.bmp']:
        count, _ = estimator.process_image(args.input, args.output)
        print(f"Estimated crowd count: {count:.2f}")
    else:
        stats = estimator.process_video(
            args.input,
            args.output,
            show_preview=not args.no_preview,
            frame_skip=args.frame_skip
        )
        print(f"Video statistics: {stats}")

if __name__ == '__main__':
    main()