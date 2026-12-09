# Bolt Thrower LoRA

A one-epoch LoRA experiment on raw song text using [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base). This is a text-continuation model. Start it with an original opening line.

## Setup

The verified setup uses Linux, Python 3.14, and an NVIDIA RTX 3060 laptop GPU with 6 GB of VRAM.

```bash
uv venv --python 3.14
uv pip install -r requirements.txt
```

## Prepare a corpus

Put one UTF-8 plain-text file per song under `data/<album>/<song>.txt`. Keep line and stanza breaks. Use the lyric text alone and leave out alternate versions if the same song appears on multiple albums. The trainer removes exact duplicates after normalizing case and punctuation, with priority given to the holdout. Use `--holdout` to change the default album, `those-once-loyal`.

## Train and compare

```bash
.venv/bin/python lora.py train --data data
.venv/bin/python lora.py compare --data data \
  --prompt $'Under a sky of rust\nThe watchfires gutter low\n'
```

Training uses rank 8, alpha 16, a learning rate of `1e-4`, BF16, and batches of one with up to 512 tokens per example. It freezes the base weights and trains adapters on the text layers. The first run downloads about 1.75 GB of model weights from Hugging Face.

The default destination is `runs/adapter/`. It contains the adapter weights and `metrics.json`, which reports held-out loss with the adapter disabled and enabled. Pass a fresh `--output` path to train again and give that path to `compare --adapter`.

The comparison uses the same seed and decoding settings for both models and reports the longest consecutive word match against the supplied corpus for each continuation. Lower held-out loss measures better prediction on that album. Use the continuations and their overlap scores to judge how much memorization shows up in generation.

## First run

A single epoch took 55 seconds on the RTX 3060. The run used 54 training songs and held out 10 tracks from *Those Once Loyal*, including the bonus track. The catalog subset came from [LyricsWeb](https://lyricsweb.com/artist/bolt-thrower) and [LRCLIB](https://lrclib.net/docs).

| Model | Held-out loss |
| --- | ---: |
| Qwen3.5-0.8B-Base | 4.062 |
| Qwen3.5-0.8B-Base with LoRA | 3.844 |

The 5.4% loss reduction measures next-token prediction on one held-out album.
