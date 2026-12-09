# Bolt Thrower LoRA

![Bolt Thrower LoRA on Qwen3.5-0.8B. Train a rank-8 adapter on 54 songs and test it on 10 held-out tracks.](docs/experiment.svg)

Fine-tune [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) to continue lyrics from an opening line. In the first run, one epoch lowered next-token loss by **5.4%** on a held-out Bolt Thrower album. [See the results](#first-run)

## First run

Training used 54 songs and held out 10 tracks from *Those Once Loyal*, including the bonus track. One epoch took 55 seconds on an RTX 3060 laptop GPU with 6 GB of VRAM.

| Model | Next-token loss on the 10 held-out tracks ↓ |
| --- | ---: |
| Qwen3.5-0.8B-Base | 4.062 |
| Qwen3.5-0.8B-Base + LoRA | 3.844 |

For example, the prompt below produced a continuation whose longest match with the supplied corpus was two consecutive words with either model. Across all three original prompts, no adapted continuation matched more than two consecutive words. The loss measures prediction on a single album and the overlap check covers three generations.

```text
Under a sky of rust
The watchfires gutter low
```

## Run it locally

The verified setup uses Linux, Python 3.14, and an NVIDIA CUDA GPU with BF16 support. The first run downloads about 1.75 GB of model weights.

```bash
git clone https://github.com/igoldin670/bolt-thrower-lora.git
cd bolt-thrower-lora
uv venv --python 3.14
uv pip install -r requirements.txt
```

Add your own corpus under `data/<album>/<song>.txt` as one UTF-8 file per song. Keep line and stanza breaks. The default holdout directory is `data/those-once-loyal/`. Use `--holdout <album>` on both commands to pick another album. The loader removes exact duplicates after normalizing case and punctuation, keeping the holdout copy when a song appears in both splits.

```bash
.venv/bin/python lora.py train --data data
.venv/bin/python lora.py compare --data data \
  --prompt $'Under a sky of rust\nThe watchfires gutter low\n'
```

The [training script](lora.py) freezes the base model and trains rank-8 adapters on its text layers. It uses alpha 16, a learning rate of `1e-4`, BF16, and batches of one with up to 512 tokens per example. It saves adapter weights and held-out losses under `runs/adapter/`. For a second run, pass a fresh `--output` to `train` and the same path as `--adapter` to `compare`.

The comparison uses the same sampling settings and seed with the adapter disabled and enabled. It prints each continuation and its longest consecutive word match against the supplied corpus.

## Sources

The local experiment used transcriptions from [LyricsWeb](https://lyricsweb.com/artist/bolt-thrower) and [LRCLIB](https://lrclib.net/docs). Bring your own text corpus to train and evaluate the adapter.
