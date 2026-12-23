"""Record one sentence as the reference clip for a cloned voice.

Shows a sentence to read, records until Enter, cuts the silence, checks the result, plays it back
and saves it. Only record a voice that is yours or that you have permission to clone.

Needs: pip install sounddevice soundfile
Usage: python scripts/record_voice.py [--out data/my_voice.wav]
       python scripts/record_voice.py --from-file old.wav   # only clean and check a file
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
# Relaxed, conversational, about 7 seconds; uses all six Vietnamese tones.
SENTENCE = ("Chào bạn, hôm nay trời đẹp quá, mình vừa pha ấm trà nóng, "
            "bạn ngồi xuống đây nghỉ một chút rồi kể mình nghe những chuyện vui ở Hà Nội nhé.")


def record() -> tuple[np.ndarray, bool]:
    """Record until Enter. Returns the audio and whether the system lost any of it."""
    import sounddevice as sd

    chunks, lost = [], []

    def keep(data, _frames, _time, status) -> None:
        chunks.append(data[:, 0].copy())
        if status.input_overflow:
            lost.append(True)

    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=keep):
            input("🎙️  ĐANG THU. Chờ nửa giây rồi đọc. Đọc xong nhấn ENTER... ")
    except sd.PortAudioError as e:
        sys.exit(f"Không mở được micro: {e}\nKiểm tra quyền Microphone của ứng dụng đang chạy lệnh này.")
    return (np.concatenate(chunks) if chunks else np.zeros(0, np.float32)), bool(lost)


def clean(w: np.ndarray, sr: int, pad: float = 0.12, max_pause: float = 0.35) -> tuple[np.ndarray, float]:
    """Cut silence at both ends, shorten long pauses. Returns the clip and speech level over background, in dB."""
    sound = np.flatnonzero(w)
    w = w[: sound[-1] + 1] if len(sound) else w[:0]  # digital silence says nothing about the room
    h = sr // 50
    n = len(w) // h
    if n < 10:
        return w[:0], 0.0
    db = 20 * np.log10(np.sqrt((w[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-6)
    noise, speech = np.percentile(db, 5), np.percentile(db, 95)
    on = db > max(speech - 32, noise + 6)
    runs = [r for r in np.flatnonzero(np.diff(np.r_[0, on, 0])).reshape(-1, 2) if r[1] - r[0] >= 3]  # skip clicks
    margin, spans = round(pad * 50), []
    for a, b in runs:
        a, b = max(0, a - margin), min(n, b + margin)
        if spans and (a - spans[-1][1]) / 50 <= max_pause - 2 * pad:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    fade, out = np.linspace(0, 1, sr // 100, dtype=np.float32), [w[:0]]
    for a, b in spans:
        s = w[a * h : b * h].copy()
        s[: len(fade)] *= fade
        s[-len(fade):] *= fade[::-1]
        out.append(s)
    return np.concatenate(out), float(speech - noise)


def problems(raw: np.ndarray, clip: np.ndarray, sr: int, snr: float, lost: bool) -> list[str]:
    if np.abs(raw).max(initial=0) < 1e-4:
        return ["Không có tiếng. Kiểm tra quyền Microphone trong cài đặt hệ thống."]
    if len(clip) == 0:
        return ["Không nghe thấy tiếng nói."]
    secs, bad = len(clip) / sr, []
    if not 5 <= secs <= 12:
        bad.append(f"Dài {secs:.1f} giây, nên trong khoảng 5-12 giây.")
    if (np.abs(raw) > 0.99).sum() > 5:
        bad.append("Bị vỡ tiếng. Ngồi xa micro hơn hoặc nói nhỏ hơn.")
    if np.abs(raw).max() < 0.05:
        bad.append("Tiếng quá nhỏ. Ngồi gần micro hơn.")
    if snr < 30:
        bad.append(f"Phòng hơi ồn (giọng chỉ lớn hơn nền {snr:.0f} dB, nên trên 30). Tắt quạt, điều hòa, đóng cửa.")
    if lost:
        bad.append("Máy làm rơi một phần âm thanh khi thu, có thể nghe rè. Tắt bớt ứng dụng rồi thu lại.")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/my_voice.wav"))
    ap.add_argument("--text", default=SENTENCE, help="Sentence to read")
    ap.add_argument("--from-file", type=Path, help="Clean and check this WAV file instead of recording")
    args = ap.parse_args()
    if args.out.exists() and input(f"{args.out} đã có. Ghi đè? [c/K] ").strip().lower() != "c":
        sys.exit("Đã dừng, file cũ còn nguyên. Dùng --out để chọn tên khác.")

    while True:
        if args.from_file:
            raw, sr = sf.read(args.from_file, dtype="float32", always_2d=True)
            raw, lost = raw.mean(1), False
        else:
            print(f"\nNgồi cách micro 15-20 cm, phòng yên tĩnh, nói tự nhiên như đang trò chuyện.\n\n    {args.text}\n")
            input("Đọc thử một lần cho quen, rồi nhấn ENTER để bắt đầu thu... ")
            (raw, lost), sr = record(), SR
        clip, snr = clean(raw, sr)
        bad = problems(raw, clip, sr, snr, lost)
        print(f"\nĐã cắt khoảng lặng: {len(raw) / sr:.1f} -> {len(clip) / sr:.1f} giây.")
        print("\n".join("  ! " + b for b in bad) if bad else "  Bản thu đạt.")
        if len(clip):
            clip = clip * (0.7 / np.abs(clip).max())
        if args.from_file:
            if not len(clip):
                sys.exit(1)
        else:
            if len(clip):
                import sounddevice as sd

                print("Đang phát lại...")
                sd.play(clip, sr)
                sd.wait()
            if not len(clip) or input("Giữ bản này? [c = giữ, ENTER = thu lại] ").strip().lower() != "c":
                continue
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.out, clip, sr, subtype="PCM_16")
        print(f"Đã lưu {args.out}")
        return


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nĐã dừng, không lưu gì.")
