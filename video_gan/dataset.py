import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class VideoDataset(Dataset):
    def __init__(self, root_dir, clip_len=16, image_size=64):
        self.root_dir = root_dir
        self.clip_len = clip_len
        self.image_size = image_size
        self.files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        if len(self.files) == 0:
             print(f"Warning: No video files found in {root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        cap = cv2.VideoCapture(path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_frame = 0
        if total_frames > self.clip_len:
            start_frame = np.random.randint(0, total_frames - self.clip_len)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        for _ in range(self.clip_len):
            ret, frame = cap.read()
            if not ret:
                break

            # Resize
            frame = cv2.resize(frame, (self.image_size, self.image_size))
            # BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        # Handle edge cases where we didn't get enough frames
        if len(frames) == 0:
             # Return a black clip or raise error
             # For robustness, let's return zeros
             return torch.zeros(3, self.clip_len, self.image_size, self.image_size)

        while len(frames) < self.clip_len:
            frames.append(frames[-1])

        frames = np.array(frames) # (T, H, W, C)

        # Normalize to [-1, 1]
        frames = (frames.astype(np.float32) / 127.5) - 1.0

        # Convert to torch tensor (C, T, H, W)
        frames = torch.from_numpy(frames).permute(3, 0, 1, 2)

        return frames
