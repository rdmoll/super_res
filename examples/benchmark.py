"""Simulated benchmark with a frame-count / pixfrac sweep.

    python examples/benchmark.py --out-dir benchmark_out

Writes benchmark.json, bars.png and benchmark_images.npz for the main run,
and prints a sweep table (RMSE and bar contrast at the detector's Nyquist
period, 2 px).
"""
import argparse

from super_res.benchmark import run_benchmark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="benchmark_out")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    s = run_benchmark(out_dir=a.out_dir, seed=a.seed)["summary"]
    print("main run (16 frames, pixfrac 0.6):")
    for k, v in s["methods"].items():
        print(f"  {k:20s} rmse {v.get('rmse', 0):.4f}  contrast@2px {v['bar_contrast']['2.0']:.2f}")
    print(f"  registration error mean {s['registration_error_px']['mean']:.3f} px")

    print("\nsweep: frames, pixfrac -> rmse / contrast@2px / empty px")
    for n in (4, 8, 16, 32):
        row = []
        for pf in (1.0, 0.8, 0.6, 0.4):
            r = run_benchmark(n_frames=n, pixfrac=pf, seed=a.seed)["summary"]
            d = r["methods"]["drizzle"]
            row.append(f"{d['rmse']:.4f}/{d['bar_contrast']['2.0']:.2f}/{r['empty_output_pixels']}")
        print(f"  {n:3d}  " + "  ".join(row))


if __name__ == "__main__":
    main()
