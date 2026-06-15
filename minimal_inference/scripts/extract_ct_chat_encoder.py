"""Standalone extractor: build CT-Chat encoder.pth from the upstream CT-CLIP_v2.pt.

This is a self-contained copy of radagent/evaluation/prepare_ct_chat_encoder.py that
takes explicit paths instead of importing the repo's path constants, so it can be run
from the minimal_inference download flow with only torch installed.

The CT-Chat loader expects a bare CTViT state dict at:
    <CT_CHAT_MODELS>/models/CT-CLIP-Related/encoder.pth
The upstream CT-CLIP_v2.pt stores those weights under the "visual_transformer." prefix
alongside text-encoder and projection weights. This script strips that prefix.

Usage:
    python extract_ct_chat_encoder.py \
        --src /data/ct-chat-models/models/CT-CLIP-Related/CT-CLIP_v2.pt \
        --dst /data/ct-chat-models/models/CT-CLIP-Related/encoder.pth
"""

import argparse
from pathlib import Path

import torch


REQUIRED_ENCODER_PREFIXES = (
    "spatial_rel_pos_bias.",
    "to_patch_emb.",
    "enc_spatial_transformer.",
)


def looks_like_bare_encoder(state: dict) -> bool:
    return all(
        any(isinstance(key, str) and key.startswith(prefix) for key in state)
        for prefix in REQUIRED_ENCODER_PREFIXES
    )


def has_visual_transformer(state: dict) -> bool:
    return any(
        isinstance(key, str) and key.startswith("visual_transformer.")
        for key in state
    )


def extract_visual_transformer(state: dict) -> dict:
    extracted = {
        key.removeprefix("visual_transformer."): value
        for key, value in state.items()
        if isinstance(key, str) and key.startswith("visual_transformer.")
    }
    if not extracted:
        raise ValueError(
            "No visual_transformer.* keys found in the source checkpoint. "
            "Inspect the checkpoint keys before using it as the CT-Chat encoder."
        )
    if not looks_like_bare_encoder(extracted):
        raise ValueError(
            "Extracted visual_transformer.* keys, but the result does not look "
            "like the CTViT encoder expected by CT-Chat."
        )
    return extracted


def load_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not hasattr(state, "keys"):
        raise TypeError(f"Checkpoint is not dict-like: {path}")
    return state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="Path to CT-CLIP_v2.pt")
    parser.add_argument("--dst", required=True, help="Output path for encoder.pth")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite dst if it exists and is not already a bare encoder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)

    if dst.exists():
        existing = load_checkpoint(dst)
        if looks_like_bare_encoder(existing):
            print(f"encoder.pth already exists and looks valid: {dst}")
            return
        if not args.overwrite:
            raise FileExistsError(
                f"{dst} exists but is not a bare CTViT encoder. "
                "Move it aside or rerun with --overwrite."
            )

    source_state = load_checkpoint(src)
    encoder_state = extract_visual_transformer(source_state)

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder_state, dst)

    print(f"Read CT-CLIP checkpoint: {src}")
    print(f"Extracted encoder keys: {len(encoder_state)}")
    print(f"Wrote CT-Chat encoder: {dst}")


if __name__ == "__main__":
    main()
