# Chotu-TTS Training (v0.3)

Training code for Chotu-TTS v0.3. Lives in the repo only (**not shipped** in the `chotu-tts` wheel). Shared model definitions live in `src/chotu_tts/models/`.

## Data Contract

`--manifest` is a JSONL file, one row per sample:

```json
{"id": "000001", "text": "Hello world.", "audio_path": "wavs/000001.wav", "feat_path": "feats/000001.npz", "spk_id": 1}
```

Each `.npz` is produced by [`data/extract_features.py`](../data/README.md):

| Key | Dtype | Shape | Meaning |
|---|---|---|---|
| `ids` | `int64` | `[P]` | Phoneme IDs |
| `spk_id` | `int` | scalar | Speaker / voice index |
| `durs` | `int64` | `[P]` | Duration in 80 Hz frames per phoneme |
| `mcep` | `float32` | `[T, 48]` | Mel-cepstrum |
| `bap` | `float32` | `[T, 5]` | Aperiodicity bands |
| `log_f0` | `float32` | `[T]` | Log F0 |
| `voicing` | `float32` | `[T]` | Voicing probability |
| `energy` | `float32` | `[T]` | Log-RMS energy |

## 3-Stage Training Recipe

| Stage | Script | Trains | Frozen |
|---|---|---|---|
| **1** | `training/train.py --stage 1` | Duration path (`emb`, `voice_table`, `encoder`, `dur_head`; or `--stage1-scope head`) | Decoder path |
| **2** | `training/train.py --stage 2` | Decoder path (`dec_in`, `dec_spk_proj`, `dec_film`, `decoder`, `out_head`) | Duration path + `voice_table` |
| **3** | `training/train_vocoder.py --stage 3` | Predictor + vocoder end-to-end | Nothing |

> `training/train.py --stage 3` is also available as a legacy full-predictor mode (trains the whole predictor except `voice_table`).

### Commands

Use `--device cuda` on GPU or `--device cpu` on CPU (`--disc-size small` reduces discriminator memory on small machines).

```bash
# Stage 1: duration path
uv run python training/train.py \
  --manifest out/data/manifest_with_feats.jsonl \
  --out-dir runs/v03_s1 \
  --stage 1 --dur-loss mse --steps 1000 --device cpu

# Stage 2: predictor decoder path (resumed from stage 1)
uv run python training/train.py \
  --manifest out/data/manifest_with_feats.jsonl \
  --out-dir runs/v03_s2 \
  --stage 2 --steps 2000 \
  --resume runs/v03_s1/checkpoints/v03_s1_latest.pt \
  --device cpu

# Stage 3: end-to-end predictor + vocoder with optional WSS + UTMOS
uv run python training/train_vocoder.py \
  --manifest out/data/manifest_with_feats.jsonl \
  --out-dir runs/v03_s3 \
  --stage 3 \
  --init-predictor runs/v03_s2/checkpoints/v03_s2_latest.pt \
  --w-wss 2.0 --wss-every 4 \
  --w-utmos 1.0 --utmos-every 4 \
  --eval-wss --eval-utmos \
  --device cpu
```

> `--steps` is the **total** step count. When resuming from a checkpoint at step 1000, pass `--steps 2000` to run 1000 more steps. You can also bound runs by wall-clock time with `--max-minutes`.

### Polishing the vocoder for the smooth-joins export

`export_onnx.py --smooth-joins` joins frames differently from the plain vocoder, so train on the same joining, and let the perceptual losses outweigh the mel loss:

```bash
uv run python training/train_vocoder.py \
  --manifest out/data/manifest_with_feats.jsonl --out-dir runs/v03_polish --steps 1500 \
  --init-ckpt runs/v03_s3/checkpoints/v03_s3_latest.pt --init-predictor runs/v03_s3/checkpoints/v03_s3_latest.pt \
  --init-disc --disc-size fast --smooth-joins --w-mel 5 --w-wss 10 --w-utmos 1 \
  --freeze-predictor --train-latent --no-init-voice-table --batch-size 4 --crop-frames 128 \
  --lr-voc-mult 1.0 --lr-d 1e-4 --warmup-steps 50
```

On the cloned Vietnamese voice this raised speaker similarity from 0.596 to 0.617 with the same reading errors (25 and 27 on 300 unseen lines). Most of the gain is there by step 1000. UTMOS also rises, but it is a training loss here, so judge naturalness by ear.

### Optional Perceptual Losses (`training/perceptual.py`)

Loaded lazily only when enabled:

- **WSS** = `1 - cosine(WeSpeaker(fake), WeSpeaker(real))` using ResNet34/TSTP (`Wespeaker/wespeaker-voxceleb-resnet34-LM`).
- **UTMOS** = `-mean(MOS(fake))` using `tarepan/SpeechMOS` (`utmos22_strong`).

## Held-Out Eval

Records are appended to `<out-dir>/eval_log.jsonl`:

| Stage | Metrics |
|---|---|
| 1 | Duration `mae`, Pearson `r`, total `ratio` vs ground-truth alignment |
| 2 | Loss terms + duration metrics |
| 3 (predictor legacy) | Same as stage 2; add `--eval-vocoder <ckpt>` for `mel_sim`, `wss_sim`, `utmos` |
| 3 (E2E) | `mel_sim`, `wss_sim`, `utmos`, and duration metrics |

`wss_sim = 1 - WSS loss` (`1.0` = same speaker). `utmos` is predicted MOS.

## Outputs

```text
runs/v03_s3/
  train_log.jsonl
  eval_log.jsonl
  checkpoints/
    v03_s3_step100.pt ...
    v03_s3_latest.pt
```

Checkpoints store model config, weights, optimizer state, and step count for resuming or export.

## Helper Scripts

Located in `scripts/`:

| Script | Usage |
|---|---|
| `scripts/run_short.sh` | Runs the full 3-stage pipeline end-to-end and generates sample WAVs. Example: `MANIFEST=out/data/manifest_with_feats.jsonl OUT_DIR=runs/short bash scripts/run_short.sh` |
| `scripts/run_overnight.sh` | Time-budgeted overnight 3-stage CPU chain (`BUDGET_S1=120 BUDGET_S2=60 BUDGET_S3=360` minutes by default). Example: `MANIFEST=out/data/manifest_with_feats.jsonl OUT_DIR=runs/overnight bash scripts/run_overnight.sh` |
| `scripts/sample_checkpoints.py` | Synthesizes one sample WAV per stage checkpoint for quick listening checks. Example: `uv run python scripts/sample_checkpoints.py --run-dir runs/short --out-dir runs/short/samples` |

Override defaults with env vars like `PY`, `STEPS`, `BATCH`, `CROP`, `E2E_BATCH`, `E2E_CROP`, `INIT_VOC`, `OMP_NUM_THREADS`.

## ONNX Export

`training/export_onnx.py` exports the stateful streaming ONNX bundle from a checkpoint:

- `<prefix>_fp32.onnx`
- `<prefix>_int8.onnx`
- `<prefix>_int8_min.onnx` (sub-1 MB)
- `voices/*.bin` + `voices/index.json`
- `vocab.json`
- `stream_export_summary.json`

```bash
uv run --extra export python training/export_onnx.py \
  --ckpt runs/v03_s3/checkpoints/v03_s3_latest.pt \
  --out-dir runs/export/v03_stream
```

Without `--ckpt`/`--vocab` it uses the Hugging Face `chotu_tts_v0_3.pt` and `vocab.json`. Exported artifacts are gitignored; the HF repo remains canonical.

## Layout

```text
training/
  config.py          # TrainConfig dataclass, loss weights, and stage settings
  dataset.py         # Manifest + npz loader, aligned feature/wav crops, p->f expansion
  losses.py          # Duration (MSE/L1) + metrics, mcep, lf0/energy, bap/voicing BCE
  train.py           # Predictor trainer (stages 1, 2, and legacy 3)
  train_vocoder.py   # End-to-end trainer (stage 3: predictor + vocoder)
  discriminators.py  # MPD + MRD discriminators (HiFi-GAN style) + hinge/FM losses
  perceptual.py      # Optional lazy WSS (WeSpeaker) + UTMOS losses
  eval.py            # Held-out evaluation helpers
  export_onnx.py     # Streaming ONNX export (fp32 / int8 / sub-1 MB int8-min)
  onnx_graph.py      # Graph dedup, ORT optimization, FFT/DSP MatMul detection
  onnx_quant.py      # INT8/FP16 table packing, tensor-name minification
```

## Tests

`tests/unit/training/` covers manifest loading, frame mapping, batch/crop alignment, loss finiteness/masking, duration metrics, stage freezing, and synthetic smoke runs.

```bash
uv run pytest tests/unit/training/ -q
```
