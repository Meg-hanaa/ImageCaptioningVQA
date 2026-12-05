#!/usr/bin/env python3
"""
Shrink a training checkpoint to just what inference needs.

Training checkpoints (e.g. outputs/clip_iu_vitb32/clip_iu_epoch_3.pt) also store the
optimizer state, which is only needed to resume training and is roughly as large as
the model itself. This writes a new file without it; the original is left untouched.

Usage:
    python scripts/strip_checkpoint.py outputs/clip_iu_vitb32/clip_iu_epoch_3.pt
    -> outputs/clip_iu_vitb32/clip_iu_epoch_3_model_only.pt
"""

import argparse
import os

import torch

DROP_KEYS = ("optimizer_state_dict", "optimizer", "scheduler_state_dict", "scheduler", "scaler")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--output", default="", help="default: <name>_model_only.pt next to the input")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise SystemExit("Not a dict checkpoint; nothing to strip.")

    dropped = [k for k in DROP_KEYS if k in ckpt]
    slim = {k: v for k, v in ckpt.items() if k not in DROP_KEYS}
    if "model_state_dict" not in slim and "state_dict" not in slim:
        raise SystemExit("No model weights found in this checkpoint; refusing to write.")

    out = args.output or os.path.splitext(args.checkpoint)[0] + "_model_only.pt"
    torch.save(slim, out)

    # verify the new file loads and has the same weights
    check = torch.load(out, map_location="cpu", weights_only=False)
    key = "model_state_dict" if "model_state_dict" in slim else "state_dict"
    same = all(torch.equal(slim[key][k], check[key][k]) for k in slim[key])

    mb = lambda p: os.path.getsize(p) / 1e6  # noqa: E731
    print(f"Removed: {', '.join(dropped) or 'nothing'}")
    print(f"{args.checkpoint}: {mb(args.checkpoint):,.0f} MB -> {out}: {mb(out):,.0f} MB")
    print("Weights identical after reload:", same)
    if same and dropped:
        print("You can now delete the original file.")


if __name__ == "__main__":
    main()
