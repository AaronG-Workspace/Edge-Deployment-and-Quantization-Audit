"""Step 6a: corrupted copies of the 80 test images with the fixed values in thresholds.md (p = 1.0, seeded).

Writes results/corruptions.json (the exact Albumentations calls) before any image, then lossless PNGs with the
original filenames to data/corrupted/{corruption}/{severity}/. Pixel-level only, so GT boxes are unchanged.
Never imports src/eval.py or src/preprocess.py.

Run from the project root: python -m src.corrupt [--force]
"""
import argparse
import json

import albumentations as A
import cv2
import numpy as np

from src.data import ROOT, SEED, load_split

OUT = ROOT / "data" / "corrupted"
LOG = ROOT / "results" / "corruptions.json"
SEVERITIES = (1, 2, 3)
# thresholds.md corruption suite, severity 1 / 2 / 3.
NOISE_STD = (10, 25, 50)  # Gaussian noise std on the 0-255 scale
BLUR_KERNEL = (7, 15, 25)  # motion blur kernel size, px
GAMMA_PERCENT = (150, 220, 300)  # low light gamma 1.5 / 2.2 / 3.0, in albumentations' percent units
CONTRAST = (-0.2, -0.4, -0.6)  # low light contrast change, applied after gamma
RAIN = ((10, 3, 0.9), (20, 5, 0.8), (30, 7, 0.7))  # drop length, blur, brightness coefficient
NOTES = {
    "low_light": "contrast c uses albumentations' native RandomBrightnessContrast semantics: pixel * (1 + c), a scale "
                 "toward black ('contrast -0.2' = x0.8), not a stretch around the image mean",
    "motion_blur": "direction_range=(0, 0) and allow_shifted=False keep the kernel symmetric and centered, so image "
                   "content does not move and GT boxes stay valid; the angle (0-360) is drawn per image from its seed",
    "gaussian_noise": "albumentations 2.0.8 truncates the float noise toward zero when adding it to uint8 (the share of "
                      "zero differences on mid-gray matches truncation, not rounding), so the delivered std is about 0.4 "
                      "below the target: see checks.noise_std. The call is used as named; no compensation",
    "seed": "per image: int(md5[:8], 16) of the clean test image, set with Compose.set_random_seed before each image; "
            "the same seed for every condition, so an image keeps its blur angle, rain slant and noise draw across severities",
    "defaults": "parameters thresholds.md does not fix stay at albumentations defaults; the to_dict() entries list every value",
}


def conditions():
    """[(corruption, severity, Compose)] in thresholds.md order."""
    out = []
    for i, s in enumerate(SEVERITIES):
        std, kernel, (length, blur, bright) = NOISE_STD[i] / 255, BLUR_KERNEL[i], RAIN[i]
        out += [
            ("gaussian_noise", s, [A.GaussNoise(std_range=(std, std), mean_range=(0, 0), p=1.0)]),
            ("motion_blur", s, [A.MotionBlur(blur_limit=(kernel, kernel), direction_range=(0, 0), allow_shifted=False, p=1.0)]),
            ("low_light", s, [A.RandomGamma(gamma_limit=(GAMMA_PERCENT[i], GAMMA_PERCENT[i]), p=1.0),
                              A.RandomBrightnessContrast(brightness_limit=(0, 0), contrast_limit=(CONTRAST[i], CONTRAST[i]), p=1.0)]),
            ("rain", s, [A.RandomRain(drop_length=length, blur_value=blur, brightness_coefficient=bright, p=1.0)]),
        ]
    order = ["gaussian_noise", "motion_blur", "low_light", "rain"]
    return [(c, s, A.Compose(t, p=1.0)) for c, s, t in sorted(out, key=lambda x: (order.index(x[0]), x[1]))]


def apply(compose, rgb, seed):
    compose.set_random_seed(seed)
    return compose(image=rgb)["image"]


def checks(conds, rows):
    """Measured effect of each parameterized call: noise std, low-light level, motion-blur centering. Asserts limits."""
    clean = cv2.cvtColor(cv2.imread(str(ROOT / rows[0]["image_path"])), cv2.COLOR_BGR2RGB)
    gray = np.full_like(clean, 128)
    by_name = {(c, s): t for c, s, t in conds}
    out = {"image": rows[0]["image_path"], "noise_std": [], "low_light_mid_gray": [], "motion_blur_centroid_shift_px": []}
    for i, s in enumerate(SEVERITIES):
        t = by_name[("gaussian_noise", s)]
        real = float((apply(t, clean, int(rows[0]["md5"][:8], 16)).astype(np.float64) - clean).std())
        flat = float((apply(t, gray, SEED).astype(np.float64) - gray).std())  # mid-gray: almost no clipping at 0/255
        assert abs(flat - NOISE_STD[i]) <= 0.05 * NOISE_STD[i], f"noise s{s}: measured std {flat:.2f} vs {NOISE_STD[i]}"
        out["noise_std"].append({"severity": s, "target": NOISE_STD[i], "test_image": round(real, 2), "mid_gray": round(flat, 2)})

        measured = float(apply(by_name[("low_light", s)], gray, SEED).mean())
        expected = (128 / 255) ** (GAMMA_PERCENT[i] / 100) * 255 * (1 + CONTRAST[i])
        assert abs(measured - expected) <= 1.5, f"low light s{s}: mean {measured:.2f} vs pixel*(1+c) model {expected:.2f}"
        out["low_light_mid_gray"].append({"severity": s, "measured_mean": round(measured, 2), "gamma_then_scale_model": round(expected, 2)})

        square = np.zeros((200, 300, 3), np.uint8)
        square[60:110, 170:240] = 255  # off-center, so a shifted kernel would move the centroid
        ys, xs = np.mgrid[:200, :300]
        worst = 0.0
        for seed in range(SEED, SEED + 8):  # several angles
            w = apply(by_name[("motion_blur", s)], square, seed)[..., 0].astype(np.float64)
            ref = square[..., 0].astype(np.float64)
            shift = np.hypot((w * xs).sum() / w.sum() - (ref * xs).sum() / ref.sum(), (w * ys).sum() / w.sum() - (ref * ys).sum() / ref.sum())
            worst = max(worst, float(shift))
        assert worst <= 0.5, f"motion blur s{s}: content moved {worst:.2f} px"
        out["motion_blur_centroid_shift_px"].append({"severity": s, "kernel": BLUR_KERNEL[i], "worst_of_8_angles": round(worst, 3)})
    return out


def print_checks(c):
    print(f"noise check: std of corrupted minus clean (target on the 0-255 scale; {c['image']} is clipped at 0/255)")
    for r in c["noise_std"]:
        print(f"  s{r['severity']}: target {r['target']:>2}  mid-gray {r['mid_gray']:>6.2f}  test image {r['test_image']:>6.2f}")
    print("low light on mid-gray 128: measured mean vs (128/255)^gamma*255*(1+c)")
    for r in c["low_light_mid_gray"]:
        print(f"  s{r['severity']}: {r['measured_mean']:>6.2f} vs {r['gamma_then_scale_model']:>6.2f}")
    print("motion blur: worst centroid shift over 8 angles (centered kernel keeps GT boxes valid)")
    for r in c["motion_blur_centroid_shift_px"]:
        print(f"  s{r['severity']} (kernel {r['kernel']}): {r['worst_of_8_angles']:.3f} px")


def main(force=False):
    if OUT.exists() and not force:
        print(f"refusing to overwrite {OUT.relative_to(ROOT).as_posix()}/ (pass --force to rebuild, byte-identical); saved checks:")
        print_checks(json.loads(LOG.read_text(encoding="utf-8"))["checks"])
        return

    rows = load_split("test")
    conds = conditions()
    log = {
        "albumentations": A.__version__,
        "source": "thresholds.md corruption suite: fixed values, p = 1.0, seeded, test images only",
        "split": "test",
        "images": len(rows),
        "output": "data/corrupted/{corruption}/{severity}/{original filename} (lossless PNG)",
        "notes": NOTES,
        "conditions": [{"condition": f"{c}_s{s}", "corruption": c, "severity": s, "call": repr(t), "to_dict": A.to_dict(t)}
                       for c, s, t in conds],
        "checks": checks(conds, rows),
    }
    LOG.write_text(json.dumps(log, indent=1), encoding="utf-8")  # logged before any corrupted image exists or is scored
    print(f"wrote {LOG.relative_to(ROOT).as_posix()} ({len(conds)} conditions)")
    print_checks(log["checks"])

    for corruption, severity, compose in conds:
        folder = OUT / corruption / str(severity)
        folder.mkdir(parents=True, exist_ok=True)
        for row in rows:
            src = ROOT / row["image_path"]
            rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
            out = apply(compose, rgb, int(row["md5"][:8], 16))
            assert cv2.imwrite(str(folder / src.name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR)), f"write failed: {folder / src.name}"
        print(f"  {corruption}_s{severity}: {len(rows)} images -> {folder.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild data/corrupted (byte-identical)")
    main(parser.parse_args().force)
