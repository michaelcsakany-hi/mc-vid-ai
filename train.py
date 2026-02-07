import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from video_gan.dataset import VideoDataset
from video_gan.model import Generator, Discriminator, weights_init

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create checkpoints directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Dataset and DataLoader
    dataset = VideoDataset(root_dir=args.data_dir, clip_len=16, image_size=64)
    # Set num_workers=0 to avoid issues in some environments
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # Models
    netG = Generator(args.z_dim).to(device)
    netG.apply(weights_init)

    netD = Discriminator().to(device)
    netD.apply(weights_init)

    # Loss and Optimizers
    criterion = nn.BCEWithLogitsLoss()

    optimizerG = optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr, betas=(0.5, 0.999))

    print("Starting Training Loop...")
    for epoch in range(args.epochs):
        for i, real_videos in enumerate(dataloader):
            # ---------------------
            #  Train Discriminator
            # ---------------------
            netD.zero_grad()

            # Real batch
            real_videos = real_videos.to(device)
            b_size = real_videos.size(0)
            label = torch.full((b_size,), 1.0, dtype=torch.float, device=device)

            output = netD(real_videos).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()

            # Fake batch
            noise = torch.randn(b_size, args.z_dim, device=device)
            fake_videos = netG(noise)
            label.fill_(0.0)

            output = netD(fake_videos.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()

            errD = errD_real + errD_fake
            optimizerD.step()

            # -----------------
            #  Train Generator
            # -----------------
            netG.zero_grad()
            label.fill_(1.0)  # Fake labels are real for generator cost

            output = netD(fake_videos).view(-1)
            errG = criterion(output, label)
            errG.backward()
            optimizerG.step()

            if i % 10 == 0:
                print(f"[{epoch}/{args.epochs}][{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}")

        # Save checkpoint every 50 epochs or last one
        if (epoch + 1) % 50 == 0 or epoch == args.epochs - 1:
            torch.save(netG.state_dict(), os.path.join(args.checkpoint_dir, f"netG_epoch_{epoch}.pth"))
            torch.save(netD.state_dict(), os.path.join(args.checkpoint_dir, f"netD_epoch_{epoch}.pth"))
            print(f"Saved checkpoint for epoch {epoch}")

    # Save final model as latest
    torch.save(netG.state_dict(), os.path.join(args.checkpoint_dir, "netG_latest.pth"))
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training videos")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
    parser.add_argument("--z_dim", type=int, default=100, help="Latent vector dimension")

    args = parser.parse_args()
    train(args)
