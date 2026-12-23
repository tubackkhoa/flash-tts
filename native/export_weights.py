"""Write a checkpoint as the flat float32 file that engine.c reads, plus weights.h with the offsets.

Usage: PYTHONPATH=. .venv/bin/python native/export_weights.py CKPT.pt [--out out/native/weights.bin] [--check STREAM_FP32.onnx]
weights.h depends only on the architecture, so it changes only when layer shapes do.
--check compares the engine with the exported ONNX model on data/vi_eval.txt.
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent


def tensors(ckpt: Path, voice: int) -> dict[str, np.ndarray]:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    out = {}
    for k, v in ck["predictor_state_dict"].items():
        if k == "voice_table":
            out["voice"] = v[voice].numpy()
        else:
            out["p_" + k.replace(".", "_")] = v.numpy()
    for k, v in ck["vocoder_state_dict"].items():
        a = v.numpy()
        if k == "win_n" or k.startswith("noise"):
            continue
        if "dwconv.weight" in k:
            a = a[:, 0].T  # [kernel, channels], so the inner loop runs over channels
        elif k == "stem.0.weight":
            a = a.transpose(2, 0, 1)  # [kernel, out, in]
        elif k.startswith("creak_re") or k.startswith("creak_im"):
            a = a[:32]
        out["v_" + k.replace(".", "_")] = a
    # The same noise bank and pitch glide as training/export_onnx.py --smooth-joins.
    spec = np.fft.rfft(np.random.default_rng(12345).standard_normal((64, 512)).astype(np.float32), axis=-1)
    n = np.arange(512.0)
    before, after = np.minimum(n, 256), np.maximum(n - 256, 0)
    out |= {"noise_re": spec.real, "noise_im": spec.imag,
            "glide_prev": (0.5 * before**2 - 256 * before) / 300, "glide_next": 0.5 * after**2 / 300}
    return {k: np.ascontiguousarray(a, dtype=np.float32) for k, a in out.items()}


def check(model: Path, weights: Path) -> None:
    from chotu_tts import OnnxBackend
    from chotu_tts.cli.textnorm import text_to_phoneme_ids
    from native.serve import Engine

    vocab = weights.with_name("vocab.json")
    ref = OnnxBackend(model_path=model, vocab_path=vocab, chunk_size=9999, lookahead=0, chunk_growth=0)
    eng = Engine(weights)
    at = re.search(r"#define voice \(W \+ (\d+)\)", (HERE / "weights.h").read_text())
    voice = np.fromfile(weights, "<f4")[int(at[1]) :][:224].reshape(1, 224)
    snr = []
    for line in Path("data/vi_eval.txt").read_text(encoding="utf-8").splitlines():
        ids = text_to_phoneme_ids(line, vocab, "vn_clone")
        a, b = np.concatenate(list(ref._synth_ids(ids, voice))), eng.synth(ids)
        assert len(a) == len(b), f"different length: {line}"
        snr.append(10 * np.log10((a**2).sum() / (((a - b) ** 2).sum() + 1e-20)))
    print(f"{len(snr)} lines, same lengths. Engine against ONNX: median {np.median(snr):.0f} dB, worst {min(snr):.0f} dB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out/native/weights.bin"))
    ap.add_argument("--vocab", type=Path, default=Path("out/vi/vocab.json"), help="Copied next to the weights")
    ap.add_argument("--voice", type=int, default=0)
    ap.add_argument("--check", type=Path)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.vocab, args.out.with_name("vocab.json"))
    head, off = "// Written by export_weights.py: where each tensor starts in weights.bin.\n", 0
    with args.out.open("wb") as f:
        for name, a in tensors(args.ckpt, args.voice).items():
            f.write(a.tobytes())
            head += f"#define {name} (W + {off})\n"
            off += a.size
    head += f"#define N_WEIGHTS {off}\n"
    if not (HERE / "weights.h").exists() or (HERE / "weights.h").read_text() != head:
        (HERE / "weights.h").write_text(head)
    print(f"{args.out}: {off * 4 / 1e6:.1f} MB")
    if args.check:
        check(args.check, args.out)


if __name__ == "__main__":
    main()
