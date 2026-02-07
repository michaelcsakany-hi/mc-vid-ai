import argparse
import torch
import cv2
import numpy as np
import os
from video_gan.model import Generator

def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Infer z_dim from checkpoint shape if possible, or assume default/arg
    # The checkpoint keys are 'linear.weight', etc.
    # 'linear.weight' shape is (out_features, in_features). in_features is z_dim.
    if 'linear.weight' in checkpoint:
        z_dim = checkpoint['linear.weight'].shape[1]
    else:
        z_dim = args.z_dim

    netG = Generator(z_dim).to(device)
    netG.load_state_dict(checkpoint)
    netG.eval()

    # Generate
    print("Generating video...")
    with torch.no_grad():
        noise = torch.randn(1, z_dim, device=device)
        fake_video = netG(noise)

    # Post-process
    # Shape: (1, 3, 16, 64, 64) -> (16, 64, 64, 3)
    fake_video = fake_video.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()

    # Denormalize: [-1, 1] -> [0, 255]
    fake_video = ((fake_video + 1.0) / 2.0 * 255.0).astype(np.uint8)

    # Save
    T, H, W, C = fake_video.shape
    fps = 4.0 # Slow down to see it clearly, or 10.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (W, H))

    for i in range(T):
        frame = fake_video[i]
        # RGB to BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame)

    out.release()
    print(f"Saved generated video to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to generator checkpoint")
    parser.add_argument("--output", type=str, default="generated.mp4", help="Output video path")
    parser.add_argument("--z_dim", type=int, default=100, help="Latent vector dimension (if not inferred)")

    args = parser.parse_args()
    generate(args)
