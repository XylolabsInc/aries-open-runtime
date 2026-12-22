#!/usr/bin/env python3
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: Apache-2.0
"""Write the host tensors of `aries-rt smolvla` from the lerobot/smolvla_base checkpoint: token embeddings, image positions and norms,
as they are stored there. usage: smolvla_host_file.py model.safetensors smolvla_host.safetensors"""
import json
import struct
import sys


def names():
    vlm, expert = "model.vlm_with_expert.vlm.model", "model.vlm_with_expert.lm_expert"
    yield "token_embedding", f"{vlm}.text_model.embed_tokens.weight"
    yield "vision_position", f"{vlm}.vision_model.embeddings.position_embedding.weight"
    for part in ("weight", "bias"):
        yield f"vision_norm.{part}", f"{vlm}.vision_model.post_layernorm.{part}"
        for i in range(12):
            for ours, theirs in (("attention_norm", "layer_norm1"), ("ffn_norm", "layer_norm2")):
                yield f"vision_{i:02}.{ours}.{part}", f"{vlm}.vision_model.encoder.layers.{i}.{theirs}.{part}"
    yield "expert_norm.weight", f"{expert}.norm.weight"
    for tower, root in (("prefix", f"{vlm}.text_model"), ("expert", expert)):
        for i in range(16):
            for ours, theirs in (("attention_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm")):
                yield f"{tower}_{i:02}.{ours}.weight", f"{root}.layers.{i}.{theirs}.weight"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], "rb") as source:
        size = struct.unpack("<Q", source.read(8))[0]
        tensors = json.loads(source.read(size))
        header, data, at = {}, [], 0
        for ours, theirs in names():
            entry = tensors[theirs]
            start, end = entry["data_offsets"]
            source.seek(8 + size + start)
            data.append(source.read(end - start))
            header[ours] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [at, at + end - start]}
            at += end - start
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(sys.argv[2], "wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        out.writelines(data)
    print(f"{sys.argv[2]}: {len(header)} tensors, {8 + len(text) + at} bytes")


if __name__ == "__main__":
    main()
