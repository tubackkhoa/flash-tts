"""Local web page for the native Apple-silicon engine: type text, hear it, and watch the speed live.

Usage:
  PYTHONPATH=. .venv/bin/python native/export_weights.py CKPT.pt     # once per model
  PYTHONPATH=. .venv/bin/python native/serve.py                      # then open http://127.0.0.1:8080
Builds the engine with clang when engine.c changed. Listens on this computer only.
"""
import argparse
import ctypes as C
import io
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # sentences run in parallel, not matrix products

import numpy as np

HERE, ROOT = Path(__file__).parent, Path(__file__).parents[1]
SR, MAX_TEXT, MAX_THREADS = 24000, 5000, min(os.cpu_count() or 1, 64)
FLAGS = ["-O3", "-mcpu=apple-m1", "-fno-math-errno", "-fno-trapping-math", "-fassociative-math", "-fno-signed-zeros",
         "-DACCELERATE_NEW_LAPACK", "-Wall", "-shared", "-fPIC", "-framework", "Accelerate"]


def build() -> Path:
    lib, src = ROOT / "out/native/libchotu.dylib", [HERE / "engine.c", HERE / "weights.h"]
    if not lib.exists() or lib.stat().st_mtime < max(f.stat().st_mtime for f in src):
        lib.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["clang", *FLAGS, str(src[0]), "-o", str(lib)], check=True)
    return lib


class Engine:
    """The C engine with a pool of working buffers, one per thread. One model per process."""

    def __init__(self, weights: Path):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            sys.exit("This engine needs a Mac with Apple silicon.")
        L = self.lib = C.CDLL(str(build()))
        ints, floats = C.POINTER(C.c_int), C.POINTER(C.c_float)
        L.eng_new.restype, L.eng_memory_mb.restype = C.c_void_p, C.c_double
        L.eng_load.argtypes = [C.c_char_p]
        L.eng_speak.argtypes = [C.c_void_p, ints, C.c_int, C.POINTER(floats)]
        L.eng_bench_start.argtypes = [C.c_int, C.c_double, ints, ints, C.c_int]
        L.eng_bench_read.argtypes = [C.POINTER(C.c_double)] * 2
        if L.eng_load(os.fsencode(weights)):
            sys.exit(f"{weights} is missing or made for another model. Run native/export_weights.py first.")
        self.pool = queue.SimpleQueue()
        for _ in range(MAX_THREADS):
            self.pool.put(L.eng_new())
        self.workers = ThreadPoolExecutor(MAX_THREADS)

    def synth(self, ids: list[int]) -> np.ndarray:
        ctx, audio = self.pool.get(), C.POINTER(C.c_float)()
        try:
            n = self.lib.eng_speak(ctx, (C.c_int * len(ids))(*ids), len(ids), C.byref(audio))
            if n < 0:
                raise ValueError("Câu quá dài. Hãy thêm dấu chấm hoặc dấu phẩy.")
            return np.ctypeslib.as_array(audio, (n,)).copy()
        finally:
            self.pool.put(ctx)

    def synth_all(self, sentences: list[list[int]]) -> np.ndarray:
        return np.concatenate(list(self.workers.map(self.synth, sentences)))

    def bench_start(self, threads: int, seconds: float, sentences: list[list[int]]) -> bool:
        flat = [i for s in sentences for i in s]
        ids, lens = (C.c_int * len(flat))(*flat), (C.c_int * len(sentences))(*map(len, sentences))
        if self.lib.eng_bench_start(threads, seconds, ids, lens, len(sentences)):
            return False
        self.bench_input = ids, lens  # the C side reads these until the test ends
        return True

    def bench_read(self) -> dict:
        audio, elapsed = (C.c_double * 64)(), C.c_double()
        left = self.lib.eng_bench_read(audio, C.byref(elapsed))
        return {"running": left > 0, "elapsed": elapsed.value, "audio": list(audio), "memory": self.lib.eng_memory_mb()}


def split(text: str, limit: int = 180) -> list[str]:
    """Sentences, with long ones cut at a comma or a space: about 12 s of speech at most."""
    out = []
    for s in re.split(r"(?<=[.!?…;:])\s+|\n+", text.strip()):
        while len(s) > limit:
            cut = max(s.rfind(", ", 0, limit) + 1, 0) or s.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            out.append(s[:cut])
            s = s[cut:].strip()
        out.append(s)
    return [s for s in out if re.search(r"\w", s)]


def wav(audio: np.ndarray) -> bytes:
    import soundfile as sf

    f = io.BytesIO()
    sf.write(f, audio, SR, format="WAV", subtype="PCM_16")
    return f.getvalue()


def make_handler(eng: Engine, vocab: Path, port: int):
    from chotu_tts.cli.textnorm import text_to_phoneme_ids

    phonemize_lock = threading.Lock()

    def phonemes(sentences: list[str]) -> list[list[int]]:
        with phonemize_lock:
            return [text_to_phoneme_ids(s, vocab, "vn_clone") for s in sentences]

    samples = phonemes((ROOT / "data/vi_eval.txt").read_text(encoding="utf-8").splitlines())
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, kind: str, headers: dict | None = None) -> None:
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", **(headers or {})}.items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def json(self, data: dict, code: int = 200) -> None:
            self.reply(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def local(self) -> bool:  # other websites open in the browser must not reach this server
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (not origin or origin.removeprefix("http://") in hosts):
                return True
            self.json({"error": "forbidden"}, 403)
            return False

        def do_GET(self) -> None:
            if not self.local():
                return
            if self.path == "/":
                self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self.json({"chip": chip, "cores": MAX_THREADS, "memory": eng.lib.eng_memory_mb()})
            elif self.path == "/bench":
                self.json(eng.bench_read())
            else:
                self.json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self.local():
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size > 8 * MAX_TEXT:
                    raise ValueError("Văn bản quá dài.")
                req = json.loads(self.rfile.read(size))
                if self.path == "/speak":
                    parts = split(str(req["text"])[:MAX_TEXT])
                    if not parts:
                        raise ValueError("Hãy nhập một câu để đọc.")
                    t0 = time.perf_counter()
                    ids = phonemes(parts)
                    t1 = time.perf_counter()
                    audio = eng.synth_all(ids)
                    t2 = time.perf_counter()
                    self.reply(200, wav(audio), "audio/wav", {
                        "X-Seconds": len(audio) / SR, "X-Engine-Ms": 1000 * (t2 - t1), "X-Phonemize-Ms": 1000 * (t1 - t0),
                        "X-Sentences": len(parts), "X-Memory": eng.lib.eng_memory_mb()})
                elif self.path == "/bench":
                    threads, seconds = int(req["threads"]), float(req["seconds"])
                    if not (1 <= threads <= MAX_THREADS and 1 <= seconds <= 30):
                        raise ValueError("Số luồng hoặc thời gian không hợp lệ.")
                    ok = eng.bench_start(threads, seconds, samples)
                    self.json({"started": ok}, 200 if ok else 409)
                else:
                    self.json({"error": "not found"}, 404)
            except (ValueError, KeyError, TypeError) as e:
                self.json({"error": str(e)}, 400)

        def log_message(self, *_args) -> None:
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=ROOT / "out/native/weights.bin")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    eng = Engine(args.weights)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(eng, args.weights.with_name("vocab.json"), args.port))
    print(f"http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
