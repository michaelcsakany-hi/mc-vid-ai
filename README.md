# Video GAN

A Generative Adversarial Network (GAN) for generating short video clips.

## Features

- **Local Training**: Train on your own video dataset without any API calls.
- **Fast Generation**: Generates 16-frame 64x64 videos instantly.
- **Customizable**: Adjust latent dimension, training epochs, and more.

## Installation

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Data

Create a directory (e.g., `data`) and place your video files (`.mp4`, `.avi`, `.mov`, `.mkv`) inside. The videos will be automatically resized to 64x64 and clipped to 16 frames during training.

### 2. Train

Run the training script:

```bash
python train.py --data_dir data --epochs 100 --batch_size 16
```

Arguments:
- `--data_dir`: Path to the directory containing training videos (Required).
- `--checkpoint_dir`: Directory to save model checkpoints (Default: `checkpoints`).
- `--epochs`: Number of training epochs (Default: 100).
- `--batch_size`: Batch size (Default: 16).
- `--lr`: Learning rate (Default: 0.0002).
- `--z_dim`: Latent vector dimension (Default: 100).

### 3. Generate

Generate a video using a trained checkpoint:

```bash
python generate.py --checkpoint checkpoints/netG_latest.pth --output generated_video.mp4
```

Arguments:
- `--checkpoint`: Path to the generator checkpoint (Required).
- `--output`: Output video filename (Default: `generated.mp4`).
- `--z_dim`: Latent vector dimension (Default: 100).

## Model Architecture

- **Generator**: A 3D Transposed Convolutional Network that maps a latent vector `z` to a video tensor `(3, 16, 64, 64)`.
- **Discriminator**: A 3D Convolutional Network that classifies videos as real or fake.

## Notes

- Training on CPU is possible but slow. A CUDA-enabled GPU is recommended for faster training.
- The default configuration generates 64x64 videos with 16 frames. You can modify `video_gan/dataset.py` and `video_gan/model.py` to change these parameters (requires code changes).
