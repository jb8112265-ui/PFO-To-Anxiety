import os
import random
import torch
import numpy as np
import skimage as ski
from torchvision.transforms.functional import resize


# Video normalization parameters
VIDEO_MEAN = 27.9297816
VIDEO_STD = 49.908389


def video_sample(view_path, num_frames=16):
    """
    Sample frames from a video folder.

    Args:
        view_path: Path to folder containing video frames
        num_frames: Number of frames to sample (default: 16)

    Returns:
        Tensor of shape (num_frames, H, W, C)
    """
    stride = 2
    imgs_path = os.listdir(view_path)

    def sort_fn(x):
        try:
            return int(x.split(".")[0])
        except:
            print(view_path, x)
            return 500
    imgs_path = sorted(imgs_path, key=sort_fn)
    frame_t0 = 0
    frame_t1 = len(imgs_path) - 1

    if frame_t1 - frame_t0 < num_frames * stride:
        idxes = np.arange(frame_t0, frame_t1, stride)
    else:
        space = frame_t1 - num_frames * stride
        start_idx = random.randint(0, space)
        idxes = np.arange(start_idx, frame_t1, stride)[:num_frames]

    imgs = []
    for idx in idxes:
        img_path = os.path.join(view_path, imgs_path[idx])
        if not os.path.exists(img_path):
            raise RuntimeError(f"{img_path} not found!")
        img = ski.io.imread(img_path)
        if len(img.shape) == 2:
            img = torch.from_numpy(img)[None, ...]
            img = img.repeat((3, 1, 1))
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = torch.from_numpy(img[..., :3]).permute([2, 0, 1])
        else:
            img = torch.from_numpy(img).permute([2, 0, 1])
        imgs.append(img)

    if len(imgs) < num_frames:
        for _ in range(num_frames - len(imgs)):
            imgs.append(torch.zeros_like(img))

    return torch.stack(imgs)


def load_view(view_data_path, num_frames=16):
    """
    Load and preprocess video data for model input.

    Args:
        view_data_path: Path to folder containing video frames
        num_frames: Number of frames to sample (default: 16)

    Returns:
        Preprocessed video tensor of shape (1, C, F, H, W)
    """
    view_data = video_sample(view_data_path, num_frames)
    view_data = view_data.float().permute([1, 0, 2, 3])
    view_data = resize(view_data, [224, 224], antialias=None)
    view_data.sub_(VIDEO_MEAN).div_(VIDEO_STD)
    return view_data[None, ...]


def normalize_covariates(cov, mean=None, std=None):
    """
    Normalize covariates using z-score normalization.

    Args:
        cov: Covariate tensor
        mean: Mean values for normalization (if None, uses training mean)
        std: Std values for normalization (if None, uses training std)

    Returns:
        Normalized covariates
    """
    if mean is not None and std is not None:
        cov = (cov - torch.tensor(mean)) / (torch.tensor(std) + 1e-8)
    return cov
