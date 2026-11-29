"""Converte modelo OpenAI Whisper (.pt) local para formato GGML C++ (f16 ou q8_0) offline."""

import base64
import os
import struct
import numpy as np
import torch
import whisper


def quantize_q8_0(data: np.ndarray) -> bytes:
    """Quantiza array float32 em blocos GGML Q8_0 (32 elementos -> 2B fp16 scale + 32B int8)."""
    flat = data.astype(np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    d = amax / 127.0
    id_scale = np.where(d > 0.0, 1.0 / d, 0.0)
    qs = np.clip(np.round(flat * id_scale), -127, 127).astype(np.int8)
    scales = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    packed = np.concatenate([scales, qs.view(np.uint8)], axis=1)
    return packed.tobytes()


def convert_pt_to_ggml(pt_path: str, out_path: str, ftype: int = 7) -> None:
    """
    ftype=1 -> float16
    ftype=7 -> Q8_0 (8 bits, ~45% menor e mais rápido na CPU)
    """
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=True)
    dims = checkpoint["dims"]
    state_dict = checkpoint["model_state_dict"]

    n_mels = dims["n_mels"]
    assets_dir = os.path.join(os.path.dirname(whisper.__file__), "assets")
    filters = np.load(os.path.join(assets_dir, "mel_filters.npz"))[f"mel_{n_mels}"]

    tiktoken_path = os.path.join(assets_dir, "multilingual.tiktoken")
    tokens: list[bytes] = []
    with open(tiktoken_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, _rank = line.split()
            tokens.append(base64.b64decode(b64))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as fout:
        fout.write(struct.pack("i", 0x67676D6C))
        fout.write(struct.pack("i", dims["n_vocab"]))
        fout.write(struct.pack("i", dims["n_audio_ctx"]))
        fout.write(struct.pack("i", dims["n_audio_state"]))
        fout.write(struct.pack("i", dims["n_audio_head"]))
        fout.write(struct.pack("i", dims["n_audio_layer"]))
        fout.write(struct.pack("i", dims["n_text_ctx"]))
        fout.write(struct.pack("i", dims["n_text_state"]))
        fout.write(struct.pack("i", dims["n_text_head"]))
        fout.write(struct.pack("i", dims["n_text_layer"]))
        fout.write(struct.pack("i", dims["n_mels"]))
        fout.write(struct.pack("i", ftype))

        fout.write(struct.pack("i", filters.shape[0]))
        fout.write(struct.pack("i", filters.shape[1]))
        fout.write(filters.astype(np.float32).tobytes())

        fout.write(struct.pack("i", len(tokens)))
        for tok in tokens:
            fout.write(struct.pack("i", len(tok)))
            fout.write(tok)

        keep_fp16_or_fp32 = (
            "encoder.conv1.bias",
            "encoder.conv2.bias",
            "encoder.conv1.weight",
            "encoder.conv2.weight",
            "encoder.positional_embedding",
            "decoder.positional_embedding",
        )

        for name, tensor in state_dict.items():
            data = tensor.squeeze().numpy()
            if name in ("encoder.conv1.bias", "encoder.conv2.bias"):
                data = data.reshape(-1, 1).astype(np.float32)

            n_dims = len(data.shape)
            if n_dims < 2 or name in keep_fp16_or_fp32:
                if (
                    n_dims >= 2
                    and ftype in (1, 7)
                    and name not in ("encoder.positional_embedding", "decoder.positional_embedding")
                    and not (ftype == 7 and name in ("encoder.conv1.bias", "encoder.conv2.bias"))
                ):
                    raw_bytes = data.astype(np.float16).tobytes()
                    t_ftype = 1
                else:
                    raw_bytes = data.astype(np.float32).tobytes()
                    t_ftype = 0
            elif ftype == 7 and data.shape[-1] % 32 == 0:
                raw_bytes = quantize_q8_0(data)
                t_ftype = 8  # GGML_TYPE_Q8_0
            elif ftype in (1, 7):
                raw_bytes = data.astype(np.float16).tobytes()
                t_ftype = 1
            else:
                raw_bytes = data.astype(np.float32).tobytes()
                t_ftype = 0

            name_bytes = name.encode("utf-8")
            fout.write(struct.pack("iii", n_dims, len(name_bytes), t_ftype))
            for dim in reversed(data.shape):
                fout.write(struct.pack("i", dim))
            fout.write(name_bytes)
            fout.write(raw_bytes)


if __name__ == "__main__":
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "whisper")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    for size in ("base", "small"):
        pt = os.path.join(cache_dir, f"{size}.pt")
        if os.path.exists(pt):
            out = os.path.join(out_dir, f"ggml-{size}-q8_0.bin")
            print(f"Convertendo (Q8_0) {pt} -> {out} ...")
            convert_pt_to_ggml(pt, out, ftype=7)
            print(f"Concluído ({os.path.getsize(out) / (1024*1024):.1f} MB)")
