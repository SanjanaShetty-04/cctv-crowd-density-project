# Sample Dataset Structure

This directory is for organizing your own crowd density estimation dataset.

## Directory Structure:
- `images/`: Place your training/test images here
- `annotations/`: Place ground truth density maps or point annotations here
- `videos/`: Place your surveillance video footage here

## Dataset Format:

### Images
- Supported formats: JPG, PNG
- Recommended resolution: 640x480 or higher
- Multiple images can be organized in subdirectories

### Annotations
- Ground truth density maps (numpy arrays or images)
- Or point annotations (CSV format: x, y coordinates)

### Videos
- Supported formats: MP4, AVI, MOV
- Can be used for inference or frame extraction

## Usage:
1. Place your surveillance footage in the `videos/` directory
2. Extract frames using: `python video_utils.py --extract-frames`
3. Annotate images if training a new model
4. Use the images for training or testing
