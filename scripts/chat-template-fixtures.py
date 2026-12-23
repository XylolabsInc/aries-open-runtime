# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Generate the chat fixtures with Hugging Face Transformers and Tokenizers.

Run with transformers==5.27.1, tokenizers==0.23.3 and jinja2==3.1.6.
Only public, revision-pinned URLs are fetched. No Hub client or credentials
are used. MXQP requests are restricted to the manifest and small named entries.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack, unpack_from
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zlib import crc32

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template

HF = "https://huggingface.co/"
MAX_ENTRY_BYTES = 55_000_000
SCRIPT = Path(__file__).resolve()
QUESTIONS = ("What is 17 * 24?", "대한민국의 수도는 어디인가요?")


def get(url, offset=None, size=MAX_ENTRY_BYTES):
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        if not 0 < size <= MAX_ENTRY_BYTES:
            raise ValueError(f"invalid MXQP range size {size}")
        last = offset + size - 1
        headers["Range"] = f"bytes={offset}-{last}"
        url += f"?mxqp_range={offset}-{last}"
    try:
        with urlopen(Request(url, headers=headers), timeout=60) as response:
            if offset is not None and (
                response.status != 206
                or not response.headers["Content-Range"].startswith(f"bytes {offset}-{last}/")
            ):
                raise ValueError(f"server refused MXQP byte range {offset}-{last}")
            data = response.read(size + 1)
    except HTTPError as error:
        if offset is None and error.code == 404:
            return None
        raise
    if len(data) > size or (offset is not None and len(data) != size):
        raise ValueError(f"unexpected response length from {url}")
    return data


class Pack:
    def __init__(self, location):
        self.url = HF + location
        header = get(self.url, 0, 64)
        magic, version, _, offset, size, crc, count, toc = unpack_from("<4sHHQQIIQ", header)
        if magic != b"MXQP" or version not in (1, 2) or crc32(header[:60]) != unpack_from("<I", header, 60)[0]:
            raise ValueError("invalid MXQP header")
        raw = get(self.url, offset, size)
        if crc32(raw) != crc:
            raise ValueError("invalid MXQP manifest CRC")
        manifest = json.loads(raw)
        self.arch = manifest["xylo_ext"]["xylo_arch"]
        self.entries = {entry["name"]: entry for entry in manifest["entries"]}
        self.count = count
        self.toc = toc

    def read(self, name):
        if name not in self.entries:
            return None
        index = self.entries[name]["toc_index"]
        if index >= self.count:
            raise ValueError(f"invalid table index for {name}")
        row = get(self.url, self.toc + 72 * index, 72)
        _, _, compression, offset, size, raw, stored_crc, raw_crc, digest = unpack("<IHHQQQII32s", row)
        if compression or size != raw:
            raise ValueError(f"fixture source {name} must be an uncompressed entry")
        data = get(self.url, offset, size)
        if crc32(data) != stored_crc or stored_crc != raw_crc or sha256(data).digest() != digest:
            raise ValueError(f"corrupt MXQP entry {name}")
        return data


def get_template(read):
    config = json.loads(read("tokenizer_config.json") or "{}")
    jinja = read("chat_template.jinja")
    template = jinja.decode() if jinja is not None else config.get("chat_template")
    if isinstance(template, list):
        template = next(entry["template"] for entry in template if entry["name"] == "default")
    special = {
        name: config[name]["content"] if isinstance(config[name], dict) else config[name]
        for name in ("bos_token", "eos_token") if config.get(name) is not None
    }
    return template, special


def eos_ids(read):
    config = read("generation_config.json")
    if config is None:
        return None
    ids = json.loads(config).get("eos_token_id", [])
    return ids if isinstance(ids, list) else [ids]


def compact_tokenizer(data, encodings, stop_ids):
    """Keep the original token IDs and every merge that can build a used BPE piece."""
    tok = json.loads(data)
    model = tok["model"]
    vocab = model["vocab"]
    needed_ids = set(stop_ids) | {i for encoding in encodings for i in encoding.ids}
    # Preserve post-processor markers even when the chat path adds no start token itself.
    post = tok.get("post_processor") or {}
    for config in post.get("processors", [post]):
        for marker in config.get("special_tokens", {}).values():
            needed_ids.update(marker["ids"])
    needed = {
        piece for piece, i in vocab.items()
        if i in needed_ids or (model.get("byte_fallback") and piece.startswith("<0x") and len(piece) == 6)
    }
    if model.get("unk_token"):
        needed.add(model["unk_token"])
    merges = []
    for merge in reversed(model["merges"]):
        left, right = merge.split(" ", 1) if isinstance(merge, str) else merge
        if left + right in needed:
            needed.update((left, right))
            merges.append(merge)
    model["merges"] = merges[::-1]
    model["vocab"] = {piece: i for piece, i in vocab.items() if piece in needed}
    tok["added_tokens"] = [token for token in tok["added_tokens"] if token["id"] in needed_ids]
    return tok


def generate(name, spec, out):
    pack = Pack(spec["pack"]) if "pack" in spec else None
    source = spec["source"]
    source_read = pack.read if source == "pack" else lambda file: get(f"{HF}{source}/{file}")
    template, special = get_template(source_read)
    expected_eos = eos_ids(source_read) if pack or "arch" in spec else None
    declared = None
    metadata = {}
    if pack:
        declared, _ = get_template(pack.read)
        config = json.loads(pack.read("config.json") or "{}")
        gemma = json.loads(pack.read("gemma4_config.json") or "{}")
        before_eos = pack.arch.get("eos_token_ids", [])
        metadata = dict(
            arch=pack.arch["family"],
            model_name=pack.arch.get("model_name"),
            model_type=config.get("text_config", config).get("model_type"),
            ple=gemma.get("hidden_size_per_layer_input"),
            pack_eos=before_eos,
            embedded_eos=eos_ids(pack.read),
            source_eos=expected_eos,
            embedded_tokenizer_config="tokenizer_config.json" in pack.entries,
        )
    else:
        before_eos = spec.get("stop_ids", expected_eos or [])
        if "arch" in spec:
            metadata = dict(
                arch=spec["arch"], model_type=spec["model_type"], model_name=name,
                ple=spec.get("ple"), pack_eos=before_eos, source_eos=expected_eos,
            )

    # The ARIES tokenizer is the reference copy for the gated originals.
    # Elsewhere verify against both the upstream and the shipped tokenizer.
    upstream_data = None if pack and (source.startswith("Xylolabs/") or source == "pack") else source_read("tokenizer.json")
    if pack and upstream_data and sha256(upstream_data).hexdigest() == pack.entries["tokenizer.json"]["sha256"]:
        pack_data = upstream_data
    else:
        pack_data = pack.read("tokenizer.json") if pack else upstream_data
    hf = Tokenizer.from_str((upstream_data or pack_data).decode())
    shipped = hf if upstream_data in (None, pack_data) else Tokenizer.from_str(pack_data.decode())

    prompts = []
    encodings = []
    for question in QUESTIONS:
        row = {"question": question}
        if not template:
            row["completion"] = shipped.encode(question).ids
        else:
            modes = {"default": {}, "thinking_off": {"enable_thinking": False}}
            if name.startswith(("Qwen3.5", "MiniCPM5")):
                modes["thinking_on"] = {"enable_thinking": True}
            for mode, options in modes.items():
                dates = {key: spec[key] for key in ("date_string", "current_date") if key in spec}
                messages = [{"role": "user", "content": question}]
                rendered, _ = render_jinja_template(
                    [messages], chat_template=template, add_generation_prompt=True,
                    **special, **dates, **options,
                )
                text = rendered[0]
                expected = hf.encode(text, add_special_tokens=False)
                assert shipped.encode(text, add_special_tokens=False).ids == expected.ids, (name, mode)
                encodings.append(expected)
                row[mode] = {"text": text, "ids": expected.ids}
        prompts.append(row)

    tokenizer = None
    if template:
        stops = set(before_eos) | set(expected_eos or []) | set(metadata.get("embedded_eos") or [])
        for token in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            if (token_id := shipped.token_to_id(token)) is not None:
                stops.add(token_id)
        tokenizer = compact_tokenizer(pack_data, encodings, stops)
        # Tokenizers otherwise reallocates out-of-vocabulary added-token IDs
        # from the reduced vocabulary size during deserialization.
        check = json.loads(json.dumps(tokenizer))
        check["model"]["vocab"].update({
            token["content"]: token["id"] for token in check["added_tokens"]
        })
        reduced = Tokenizer.from_str(json.dumps(check))
        for row in prompts:
            for case in (v for k, v in row.items() if k != "question"):
                assert reduced.encode(case["text"], add_special_tokens=False).ids == case["ids"], name

    fixture = dict(
        **metadata,
        template_sha256=sha256(template.encode()).hexdigest() if template else None,
        embedded_sha256=sha256(declared.encode()).hexdigest() if declared else None,
        runtime_default_off=spec.get("runtime_default_off", False),
        date=spec.get("date_string") or spec.get("current_date"),
        prompts=prompts,
    )
    # Keep tokenizers compact while making all expected text and ID lists readable.
    text = json.dumps(fixture, ensure_ascii=False, indent=2)
    if tokenizer:
        text = text[:-2] + ',\n  "tokenizer": ' + json.dumps(
            tokenizer, ensure_ascii=False, separators=(",", ":")
        ) + "\n}"
    (out / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    print(name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SCRIPT.with_name("chat-template-sources.json"))
    parser.add_argument("--out", type=Path, default=SCRIPT.parents[1] / "crates/aries-ext/src/pack_chat/fixtures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = json.loads(args.sources.read_bytes())
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in [pool.submit(generate, name, spec, args.out) for name, spec in sources.items()]:
            future.result()


if __name__ == "__main__":
    main()
