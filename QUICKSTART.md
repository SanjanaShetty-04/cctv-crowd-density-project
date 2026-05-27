# Quick Start Guide

Get started with crowd density estimation in 2 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Process a Video

```bash
python crowd_density_estimation.py --input your_video.mp4 --output result.mp4
```

The output will show crowd density heatmaps and estimated head count per frame.

## Step 3: Process an Image

```bash
python crowd_density_estimation.py --input image.jpg --output result.jpg
```

## Step 4: Use GPU for Faster Processing

```bash
python crowd_density_estimation.py --input video.mp4 --device cuda --output result.mp4
```

## Step 5: Process Every Nth Frame (for speed)

```bash
python crowd_density_estimation.py --input video.mp4 --output result.mp4 --frame-skip 5
```

## Training on Your Own Data

To improve accuracy on your specific crowd videos:

### 1. Prepare Training Data

- Create ground truth annotations as `.mat` files with head positions
- Place images in `datasets/sample/images/`
- Place `.mat` files in `datasets/sample/ground_truth/`
- Name them as: `GT_IMG_1.mat`, `GT_IMG_2.mat`, etc.

### 2. Run Training

```bash
python train_model.py
```

This fine-tunes CSRNet.pth on your data for 5 epochs.

## Command Line Options

```
python crowd_density_estimation.py --input INPUT [--output OUTPUT]
                                   [--model MODEL] [--device {cpu,cuda}]
                                   [--frame-skip FRAME_SKIP]

Arguments:
  --input INPUT           Path to video or image (required)
  --output OUTPUT         Path to output file (default: output.mp4/jpg)
  --model MODEL           Path to model weights (default: models/CSRNet.pth)
  --device {cpu,cuda}     Device to use (default: cpu)
  --frame-skip N          Process every Nth frame (default: 1)
```

estimator = CrowdDensityEstimator(device='cpu')

for video_file in os.listdir('videos/'):
    if video_file.endswith('.mp4'):
        stats = estimator.process_video(
            f'videos/{video_file}',
            output_path=f'output/{video_file}',
            show_preview=False
        )
        print(f"{video_file}: {stats['avg_count']:.1f} people")
```

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution**: Use CPU or reduce frame resolution
```bash
python crowd_density_estimation.py --input video.mp4 --device cpu
```

### Issue: "Video codec not supported"
**Solution**: Convert video to MP4 format
```bash
# Using ffmpeg (if installed)
ffmpeg -i input.avi -c:v libx264 output.mp4
```

### Issue: Processing is too slow
**Solution**: Use frame skipping
```bash
python crowd_density_estimation.py --input video.mp4 --frame-skip 10
```

## Next Steps

1. **Train on your data**: See `train_model.py` for training script
2. **Customize model**: Modify `CrowdDensityNet` in `crowd_density_estimation.py`
3. **Add features**: Extend the codebase with your requirements

## Need Help?

- Check `README.md` for detailed documentation
- Run `python test_system.py` to diagnose issues
- Review `example_usage.py` for code examples

Happy crowd counting! 🎉

