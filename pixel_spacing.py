"""Physical pixel size of the data, read from the original ProstateX DICOM headers.

Every slice was resized to 256x256 before training and evaluation, so the effective pixel size is
field of view / 256, with field of view = matrix size x PixelSpacing. This turns the frequencies used in the
analysis (cycles/pixel) into millimetres.

    python pixel_spacing.py
    python pixel_spacing.py --dicom_dir ../Prostate-MRI/prostatex --npy_dir ready_data

Writes local_results/pixel_spacing/per_patient.csv and summary.txt.
"""
import os
import csv
import argparse
import statistics
from collections import defaultdict

import numpy as np
import pydicom

from diffdeur_physics import split_by_patient, split_val_test

OUT_DIR = "local_results/pixel_spacing"
# Frequencies (cycles/pixel at 256x256) used in the analysis and the texture stage
FREQS = [
    ("texture mask starts", 0.175),
    ("texture cut-off f_c", 0.20),
    ("information limit (measured)", 0.215),
    ("texture mask complete", 0.225),
    ("LF Nyquist / PE-INR finest frequency (7 octaves)", 0.25),
    ("HF Nyquist (finest representable detail)", 0.50),
]


def series_header(series_dir):
    """Header of the first readable DICOM file in a series folder (pixels are not loaded)."""
    for name in sorted(os.listdir(series_dir)):
        try:
            return pydicom.dcmread(os.path.join(series_dir, name), stop_before_pixels=True)
        except Exception:
            continue
    return None


def clean_description(ds):
    """Same naming rule as data_processing.py, so series match the .npy file names."""
    desc = str(ds.get("SeriesDescription", "")).lower()
    return desc.replace(" ", "_").replace("/", "_")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dicom_dir", default="../Prostate-MRI/prostatex")
    parser.add_argument("--npy_dir", default="ready_data")
    parser.add_argument("--series", default="t2_tse_tra", help="cleaned SeriesDescription used in ready_data")
    parser.add_argument("--target", type=int, default=256, help="size the slices were resized to")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Matrix size actually stored in ready_data, per patient
    npy_shape = {}
    for f in sorted(os.listdir(args.npy_dir)):
        if f.endswith(".npy") and f.split("_")[0] not in npy_shape:
            npy_shape[f.split("_")[0]] = np.load(os.path.join(args.npy_dir, f), mmap_mode="r").shape

    _, heldout = split_by_patient(args.npy_dir)
    val_files, test_files = split_val_test(heldout)
    split_of = {f.split("_")[0]: s for s, files in (("val", val_files), ("test", test_files)) for f in files}

    series_found = defaultdict(list)
    for patient in sorted(os.listdir(args.dicom_dir)):
        for root, dirs, files in os.walk(os.path.join(args.dicom_dir, patient)):
            if not files or dirs:
                continue
            ds = series_header(root)
            if ds is not None and clean_description(ds) == args.series:
                series_found[patient].append(ds)

    rows = []
    for patient, headers in sorted(series_found.items()):
        for k, ds in enumerate(headers):
            sp_r, sp_c = (float(v) for v in ds.PixelSpacing)
            n_r, n_c = int(ds.Rows), int(ds.Columns)
            fov_r, fov_c = n_r * sp_r, n_c * sp_c
            shape = npy_shape.get(patient)
            rows.append({
                "patient": patient, "split": split_of.get(patient, "train"), "series_index": k,
                "n_series": len(headers), "rows": n_r, "cols": n_c, "spacing_row_mm": sp_r, "spacing_col_mm": sp_c,
                "slice_thickness_mm": float(ds.get("SliceThickness", float("nan"))),
                "fov_row_mm": round(fov_r, 2), "fov_col_mm": round(fov_c, 2),
                "pixel_at_256_row_mm": round(fov_r / args.target, 4), "pixel_at_256_col_mm": round(fov_c / args.target, 4),
                "npy_shape": f"{shape[0]}x{shape[1]}" if shape else "missing",
                "npy_matches": bool(shape) and tuple(shape) == (n_r, n_c),
            })
    with open(f"{OUT_DIR}/per_patient.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # One value per patient (the series that matches the stored .npy shape, else the last one, which overwrote it)
    per_patient = {}
    for r in rows:
        if r["npy_matches"] or r["patient"] not in per_patient:
            per_patient[r["patient"]] = r
    pix = [max(r["pixel_at_256_row_mm"], r["pixel_at_256_col_mm"]) for r in per_patient.values()]
    multi = sorted({r["patient"] for r in rows if r["n_series"] > 1})
    mismatch = sorted({p for p, r in per_patient.items() if not r["npy_matches"]})
    square = all(abs(r["spacing_row_mm"] - r["spacing_col_mm"]) < 1e-6 for r in rows)

    def stats(values):
        return (f"min {min(values):.3f} | median {statistics.median(values):.3f} | max {max(values):.3f} "
                f"| mean {statistics.mean(values):.3f}")

    lines = [f"Patients with a '{args.series}' series: {len(per_patient)} (DICOM: {args.dicom_dir})",
             f"Square pixels in every series: {square}",
             f"Patients with more than one '{args.series}' series (later one overwrote the .npy): {len(multi)}"
             + (f" -> {', '.join(multi[:10])}{' ...' if len(multi) > 10 else ''}" if multi else ""),
             f"Patients whose stored .npy shape does not match the DICOM matrix: {len(mismatch)}"
             + (f" -> {', '.join(mismatch[:10])}" if mismatch else ""), ""]
    by_matrix = defaultdict(list)
    for r in per_patient.values():
        by_matrix[(r["rows"], r["cols"], r["spacing_row_mm"])].append(r["fov_row_mm"])
    lines.append("Original matrix and spacing (patients | FOV):")
    for (n_r, n_c, sp), fovs in sorted(by_matrix.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {n_r}x{n_c} at {sp:.4f} mm -> FOV {statistics.median(fovs):.1f} mm  ({len(fovs)} patients)")
    lines += ["", f"Effective pixel size after resizing to {args.target}x{args.target} (mm):",
              f"  all patients:  {stats(pix)}"]
    for split in ("val", "test"):
        sub = [max(r["pixel_at_256_row_mm"], r["pixel_at_256_col_mm"]) for r in per_patient.values()
               if r["split"] == split]
        if sub:
            lines.append(f"  {split:<5} ({len(sub)}): {stats(sub)}")

    med, lo, hi = statistics.median(pix), min(pix), max(pix)
    lines += ["", "Frequencies in millimetres (period = 1 / frequency pixels; single detail = half a period):",
              f"{'':<52} {'cyc/px':>7} {'period px':>10} {'period mm (median, range)':>28} {'detail mm (median)':>19}"]
    for name, fq in FREQS:
        period_px = 1 / fq
        lines.append(f"{name:<52} {fq:7.3f} {period_px:10.2f} "
                     f"{period_px * med:12.2f} ({period_px * lo:.2f}-{period_px * hi:.2f}) {period_px * med / 2:19.2f}")
    summary = "\n".join(lines)
    print(summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")
    print(f"\nSaved {OUT_DIR}/summary.txt and per_patient.csv")
