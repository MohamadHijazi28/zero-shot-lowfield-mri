"""Way 1, step 2a: encode every HF training slice into an anchored Gaussian map (the prior's training data).

For each slice: one pass of the trained GS autoencoder, then N steps of per-image refinement from the encoder's
output with the same shape TV (gs_ae_tv1e-4: encoder 37.9 dB -> +200 steps 40.4 dB, smoothness unchanged).
HF only, no LF and no pairs. Also encodes evenly spaced HF val slices (to monitor the prior on unseen patients).

    python gs_prior/encode_gs_dataset.py                       # ~3 h on one GPU for the 6404 training slices
    python gs_prior/encode_gs_dataset.py --refine 0            # encoder maps only (~1 min)

Resumable: progress is written after every batch; rerun the same command to continue.
Writes weights_gs/maps/{maps_train.npy, maps_val.npy (float16, (N, 6, G, G)), maps_*_files.txt,
maps_*_psnr.npy (PSNR of the stored float16 map's render to HF), stats.json (per-channel normalisation)}
and local_results/gs_maps/summary.txt.
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
from gs_prior.gs_autoencoder import GSAutoencoder, HFSlices  # noqa: E402
from gs_prior.anchored_gs import CHANNELS, batch_psnr, smoothness  # noqa: E402
from gs_prior.gs_maps import SYMMETRIC_CHANNELS  # noqa: E402
from diffdeur_physics import split_by_patient, split_val_test  # noqa: E402
from main_diffdeur import DATA_DIR  # noqa: E402


def encode_split(model, files, name, args, device, tv):
    """Encodes (+ refines) files into maps_<name>.npy, batch by batch, resuming from maps_<name>.done."""
    G = model.G
    path = os.path.join(args.out_dir, f"maps_{name}.npy")
    psnr_path = os.path.join(args.out_dir, f"maps_{name}_psnr.npy")
    done_path = os.path.join(args.out_dir, f"maps_{name}.done")
    with open(os.path.join(args.out_dir, f"maps_{name}_files.txt"), "w") as f:
        f.write("\n".join(files))
    done = int(open(done_path).read()) if os.path.exists(done_path) and os.path.exists(path) else 0
    mode = "r+" if done else "w+"
    maps = np.lib.format.open_memmap(path, mode=mode, dtype=np.float16, shape=(len(files), 6, G, G))
    psnrs = np.lib.format.open_memmap(psnr_path, mode=mode, dtype=np.float32, shape=(len(files),))
    if done:
        print(f"  {name}: resuming at slice {done}/{len(files)}")
    ds = HFSlices(DATA_DIR, files)
    t0 = time.time()
    for start in range(done, len(files), args.batch):
        idx = range(start, min(start + args.batch, len(files)))
        x = torch.stack([ds[i] for i in idx]).to(device)
        with torch.no_grad():
            p = model.encode(x)
        if args.refine > 0:
            p, _ = model.renderer.fit(x, iters=args.refine, lr=3e-2, tv=tv, p_init=p)
        p16 = p.half()
        with torch.no_grad():  # fidelity of what is actually stored (float16)
            psnrs[idx.start:idx.stop] = batch_psnr(model.renderer.render(p16.float()), x).cpu().numpy()
        maps[idx.start:idx.stop] = p16.cpu().numpy()
        maps.flush()
        psnrs.flush()
        with open(done_path, "w") as f:
            f.write(str(idx.stop))
        rate = (time.time() - t0) / (idx.stop - done)
        print(f"  {name}: {idx.stop}/{len(files)} | PSNR so far {psnrs[:idx.stop].mean():.2f} dB | "
              f"{rate:.2f} s/slice, ~{rate * (len(files) - idx.stop) / 60:.0f} min left", flush=True)
    return np.load(path, mmap_mode="r"), np.load(psnr_path)


def channel_stats(maps, chunk=256):
    """Per-channel mean / std over the training maps (float64). The flip-symmetric channels get mean 0 and
    std = RMS, since the prior sees each map and its flip equally often."""
    s1, s2, n = np.zeros(6), np.zeros(6), 0
    for i in range(0, maps.shape[0], chunk):
        x = np.asarray(maps[i:i + chunk], dtype=np.float64)
        s1 += x.sum(axis=(0, 2, 3))
        s2 += (x ** 2).sum(axis=(0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean, sq = s1 / n, s2 / n
    for c in SYMMETRIC_CHANNELS:
        mean[c] = 0.0
    std = np.sqrt(np.maximum(sq - mean ** 2, 1e-12))
    return mean, std


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ae_tag", default="tv1e-4", help="autoencoder checkpoint weights_gs/ae_<tag>.pth")
    parser.add_argument("--ckpt", default=None, help="explicit autoencoder checkpoint (overrides --ae_tag)")
    parser.add_argument("--refine", type=int, default=200, help="per-image refinement steps after the encoder")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out_dir", default="weights_gs/maps")
    parser.add_argument("--val_slices", type=int, default=64, help="evenly spaced HF val slices to encode")
    parser.add_argument("--max_train", type=int, default=0, help="debug: limit the number of training slices")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = args.ckpt or f"weights_gs/ae_{args.ae_tag}.pth"
    state = torch.load(ckpt_path, map_location=DEVICE)
    model = GSAutoencoder(state["G"], state["base"], device=DEVICE).to(DEVICE).eval()
    model.load_state_dict(state["model"])
    tv = state["tv"]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running on {DEVICE} | {ckpt_path} (epoch {state['epoch']}, G={state['G']}, tv={tv}) | "
          f"refine {args.refine} steps")

    train_files, heldout = split_by_patient(DATA_DIR)  # the diffusion prior's training patients only
    if args.max_train:
        train_files = train_files[:args.max_train]
    val_files, _ = split_val_test(heldout)
    val_files = val_files[::max(1, len(val_files) // args.val_slices)][:args.val_slices]

    val_maps, val_psnr = encode_split(model, val_files, "val", args, DEVICE, tv)
    train_maps, train_psnr = encode_split(model, train_files, "train", args, DEVICE, tv)

    mean, std = channel_stats(train_maps)
    stats = {"G": state["G"], "ae_ckpt": ckpt_path, "tv": tv, "refine": args.refine, "channels": list(CHANNELS),
             "mean": mean.tolist(), "std": std.tolist(), "num_train": len(train_files), "num_val": len(val_files)}
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    sub = torch.from_numpy(np.asarray(train_maps[::max(1, len(train_files) // 512)], dtype=np.float32))
    sm = smoothness(sub)
    pct = lambda c, q: np.percentile(np.asarray(train_maps[::max(1, len(train_files) // 512), c], np.float32), q)
    lines = [f"GS maps for the prior | {ckpt_path} | G={state['G']} | encoder + {args.refine} refinement steps "
             f"(tv={tv}) | float16",
             f"train: {len(train_files)} HF slices | PSNR to HF min {train_psnr.min():.2f} | mean "
             f"{train_psnr.mean():.2f} | max {train_psnr.max():.2f}",
             f"val:   {len(val_files)} HF slices | PSNR to HF min {val_psnr.min():.2f} | mean {val_psnr.mean():.2f} "
             f"| max {val_psnr.max():.2f}", "",
             "Per-channel normalisation (train; offset_x and correlation: mean 0, flip-symmetric) and spread",
             f"{'channel':<12} {'mean':>8} {'std':>8} {'p0.1':>8} {'p99.9':>8} {'smooth':>7}"]
    for c in range(6):
        lines.append(f"{CHANNELS[c]:<12} {mean[c]:8.3f} {std[c]:8.3f} {pct(c, 0.1):8.3f} {pct(c, 99.9):8.3f} "
                     f"{sm[c]:7.2f}")
    summary = "\n".join(lines)
    print("\n" + summary)
    os.makedirs("local_results/gs_maps", exist_ok=True)
    with open("local_results/gs_maps/summary.txt", "w") as f:
        f.write(summary + "\n")
    print(f"\nSaved {args.out_dir}/ (maps, stats.json) and local_results/gs_maps/summary.txt")
