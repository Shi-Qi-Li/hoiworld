"""
PSNR / SSIM / LPIPS of HOIWorld predictions against ground-truth clips.

Reads a dataset split (metadata.csv) and the `<stem>_pred.mp4` files written by
scripts/inference.py. Metrics are computed per frame at the video resolution,
averaged over the frames of a clip, then over clips. Frame 0 is excluded by
default because the model receives it as the reference image.

Needs torch, torchmetrics (with torchvision), pandas and imageio-ffmpeg.

Usage (run from the repo root):
    python scripts/eval_video_metrics.py \
        --data_base /path/to/split --pred_dir outputs/hoiworld_scene_hands \
        --output_dir outputs/hoiworld_scene_hands/metrics

Rows in summary.csv:
    pred          the model's prediction
    static        the ground-truth first frame repeated (a no-motion baseline)
    gt_reencoded  `<stem>_gt.mp4`, the ground truth saved with the same video
                  settings as the prediction (the best score compression allows)

Columns:
    psnr, ssim    higher is better (SSIM: 11x11 Gaussian window, sigma 1.5, RGB)
    lpips_alex, lpips_vgg    lower is better
    psnr_matched  PSNR after scaling each frame to the ground truth's mean
                  brightness; shows how much of the PSNR gap is overall exposure
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import imageio.v2 as iio
import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

METRICS = ["psnr", "ssim", "lpips_alex", "lpips_vgg", "psnr_matched"]


def read_video(path):
    with iio.get_reader(path) as reader:
        return np.stack([np.asarray(f) for f in reader])


def clip_stem(data_base, video):
    """Output name used by inference.py for a metadata row."""
    stem = os.path.splitext(os.path.basename(video))[0]
    meta = os.path.join(data_base, "chunk_meta", f"{stem.split('_')[-1]}.json")
    if os.path.exists(meta):
        with open(meta) as f:
            stem = json.load(f)["stem"]
    return stem


def load_clip(args, video):
    stem = clip_stem(args.data_base, video)
    path = video if os.path.isabs(video) else os.path.join(args.data_base, video)
    gt = read_video(path)
    methods = {"pred": read_video(os.path.join(args.pred_dir, f"{stem}_pred.mp4"))}
    methods["static"] = np.repeat(gt[:1], len(gt), axis=0)
    reencoded = os.path.join(args.pred_dir, f"{stem}_gt.mp4")
    if os.path.exists(reencoded):
        methods["gt_reencoded"] = read_video(reencoded)
    for name, frames in methods.items():
        if frames.shape != gt.shape:
            raise ValueError(f"{stem}: {name} has shape {frames.shape}, ground truth {gt.shape}")
    return stem, gt, methods


def psnr(x, y):
    mse = ((x - y) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10 * torch.log10(mse)


@torch.no_grad()
def frame_metrics(x, y, lpips):
    """x, y: float frames in [0, 1], shape [N, 3, H, W]. Returns {metric: [N]}."""
    gain = y.mean(dim=(1, 2, 3), keepdim=True) / x.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    out = {
        "psnr": psnr(x, y),
        "ssim": structural_similarity_index_measure(x, y, data_range=1.0, reduction="none"),
        "psnr_matched": psnr((x * gain).clamp(0, 1), y),
    }
    for name, net in lpips.items():
        out[f"lpips_{name}"] = net(x, y, normalize=True)
    return {k: v.reshape(-1).cpu().numpy() for k, v in out.items()}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # `.net` returns one value per image; the metric object only returns the mean.
    lpips = {n: LearnedPerceptualImagePatchSimilarity(net_type=n).net.to(device).eval() for n in ("alex", "vgg")}

    samples = pd.read_csv(args.data_meta or os.path.join(args.data_base, "metadata.csv"))
    if args.mode != "all":
        samples = samples[samples["mode"] == args.mode]
    if not len(samples):
        raise SystemExit(f"no clips with mode {args.mode}")

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        clips = pool.map(lambda v: load_clip(args, v), samples["video"])
        for n, (stem, gt, methods) in enumerate(clips, 1):
            to_tensor = lambda a: torch.from_numpy(a).to(device).permute(0, 3, 1, 2).float() / 255
            for name, frames in methods.items():
                for i in range(args.skip_frames, len(gt), args.batch_size):
                    j = min(i + args.batch_size, len(gt))
                    values = frame_metrics(to_tensor(frames[i:j]), to_tensor(gt[i:j]), lpips)
                    rows += [
                        {"clip": stem, "method": name, "frame": i + k, **{m: float(values[m][k]) for m in METRICS}}
                        for k in range(j - i)
                    ]
            print(f"[{n}/{len(samples)}] {stem}", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    per_frame = pd.DataFrame(rows)
    per_clip = per_frame.groupby(["method", "clip"], sort=False)[METRICS].mean()
    summary = per_clip.groupby("method", sort=False)[METRICS].mean()
    summary.insert(0, "clips", per_clip.groupby("method").size())
    per_frame.round(5).to_csv(os.path.join(args.output_dir, "per_frame.csv"), index=False)
    per_clip.round(5).to_csv(os.path.join(args.output_dir, "per_clip.csv"))
    summary.round(5).to_csv(os.path.join(args.output_dir, "summary.csv"))
    print("\n" + summary.round(4).to_string())
    print(f"\nSaved summary.csv, per_clip.csv and per_frame.csv to {args.output_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PSNR / SSIM / LPIPS for HOIWorld predictions.")
    p.add_argument("--data_base", required=True, help="Dataset split containing metadata.csv.")
    p.add_argument("--data_meta", default=None, help="Defaults to <data_base>/metadata.csv.")
    p.add_argument("--pred_dir", required=True, help="Output directory of scripts/inference.py.")
    p.add_argument("--output_dir", required=True, help="Where to write the CSV files.")
    p.add_argument("--mode", default="all", choices=["all", "scene_hands", "scene_objects", "hands_objects"])
    p.add_argument("--skip_frames", type=int, default=1, help="Leading frames to exclude (frame 0 is an input).")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--workers", type=int, default=6, help="Video decoding threads.")
    main(p.parse_args())
