# single_letter_transformers

Tiny, **from-scratch** implementations of modern LLM architectures, each small enough
to read top to bottom and train on a laptop CPU in under a minute. Every model learns
the same toy task — **generate Turkish color names one letter at a time** — so you can
compare architectures directly instead of getting lost in scale.

Four language-model architectures, same task, side by side — all under
[`models/`](models/) — plus a fifth folder that is a different beast entirely
(a four-model audio pipeline):

| Folder                                   | Architecture           | What makes it different                                                                               |
| ---------------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------- |
| [`models/qwen3/`](models/qwen3/)         | **Qwen3 dense**        | The clean modern baseline: RMSNorm, QK-Norm, GQA, RoPE, SwiGLU, pre-norm                              |
| [`models/qwen3_5/`](models/qwen3_5/)     | **Qwen3.5 hybrid**     | Adds **Gated DeltaNet** linear-attention layers, interleaved with full attention                      |
| [`models/gemma4/`](models/gemma4/)       | **Gemma**              | **Sandwich norm**, local/global **sliding-window** attention, dual RoPE, **GeGLU**, embedding scaling |
| [`models/deepseek3/`](models/deepseek3/) | **DeepSeek-V3 sparse** | **MLA** compressed-KV attention + **MoE** with a shared expert and **aux-loss-free** load balancing   |
| [`acestep/`](acestep/)                   | **ACE-Step v1.5**      | Not an LM: a **planner LM + FSQ bridge + diffusion DiT + VAE** that turn a letter into a **waveform** |

> The goal is _clarity_, not fidelity. Each folder implements the architecture's
> signature ideas in the simplest correct form; large-scale tricks (MatFormer,
> chunked-parallel DeltaNet, 256-expert routing, 256k vocab, multi-token
> prediction, etc.) are intentionally left out. See each folder's notes for what
> is simplified.

## Bonus: fine-tuning techniques

[`lora/`](lora/) is a **teaching module, not another architecture.** It freezes any of
the four models above and shows how **LoRA, rsLoRA, DoRA, VeRA, and PiSSA** re-steer it
by training a tiny add-on (as few as **704 numbers** — smaller than its own README).
The adapter code is **architecture-agnostic**: the same `inject()` wraps the
`nn.Linear`s of qwen3 (GQA), gemma (sliding-window), or deepseek (MLA) unchanged —
only the target layer names differ, and those live in one small registry. Every file
is commented line by line, and [`lora/by_hand.py`](lora/by_hand.py) verifies each
concept on pencil-friendly numbers your students can check by hand. See
[`lora/README.md`](lora/README.md).

## Bonus: BPE tokenizer

Every model above is **character-level** — one token per Turkish letter, a fixed
~29-letter + newline vocabulary. [`BPE_tokenize.py`](BPE_tokenize.py) shows the next
step real tokenizers take: **Byte-Pair Encoding**, which starts from single characters
and repeatedly merges the most frequent adjacent pair into a new token, so common
chunks (`"al"`, `"ma"`, `" da "`) become one token instead of many.

It is a **whole-text char-level BPE** in the simplest correct form:

- `train(text, vocab_size)` — start from `sorted(set(text))`, then loop: count adjacent
  pairs, merge the most frequent one, repeat until the vocab reaches `vocab_size`. The
  merge order is saved.
- `encode(text)` — split into characters, then replay the learned merges in order.
- `decode(ids)` — join each id back to its token string. The round-trip is lossless.
- `save` / `load` — dump the vocab + merges to JSON and read them back.

```python
from BPE_tokenize import BPETokenizer

tok = BPETokenizer.from_file("data/ornek_metin.txt", vocab_size=80)
ids = tok.encode("Nasreddin Hoca")
print(ids)                 # id list
print(tok.decode(ids))     # 'Nasreddin Hoca'  (lossless round-trip)
tok.save("bpe_ornek.json") # vocab + merges
```

Walk through it in [`bpe_test.ipynb`](bpe_test.ipynb): train → show the learned merges →
encode/decode a sentence → whole-text round-trip → compression ratio → save/load. A
ready example, trained on the Nasreddin Hoca text in
[`data/ornek_metin.txt`](data/ornek_metin.txt), is saved as
[`bpe_ornek.json`](bpe_ornek.json).

## Design rules

- **One module = one file.** `config → rms_norm → rotary → attention → mlp → block → model`.
- **Each folder is self-contained** — copies of the shared simple modules live in each, so
  you can study one architecture without jumping between directories.
- **No `transformers` dependency.** Just `torch`.
- Character-level: every token is a single Turkish letter; `\n` marks the start/end of a word.

## Data

The models train on a tiny list of **Turkish color names** — small on purpose, so a run
finishes in seconds and you can eyeball what the model learned.

- [`data/renkler.txt`](data/renkler.txt) — raw colors (UPPERCASE, some multi-word lines)
- [`data/temizle_renkler.py`](data/temizle_renkler.py) — lowercases (correct Turkish `I/İ`),
  splits multi-word lines, dedupes
- [`data/temiz_renkler.txt`](data/temiz_renkler.txt) — **~35 cleaned color names**, one per
  line (29 Turkish letters + newline)

Regenerate the clean file: `cd data && python3 temizle_renkler.py`

> Want a bigger, harder task? A **Turkish first-names** dataset ships too —
> [`data/isimler.txt`](data/isimler.txt) + [`data/temizle_isimler.py`](data/temizle_isimler.py)
> (regenerate `data/temiz_isimler.txt`, ~921 names). Point any `train.py`'s `DATA_FILE`
> (or the notebook's `DATA_FILE`) at it to switch.

## Run it

Each folder works the same way. From inside a model folder:

```bash
cd models/qwen3        # or models/qwen3_5, models/gemma4, or models/deepseek3
python3 train.py        # trains a few thousand steps, prints loss, samples colors, saves a checkpoint
python3 generate.py 20      # generate 20 colors
python3 generate.py 20 0.7  # lower temperature = safer / more common colors
```

> [`acestep/`](acestep/) is the exception: same `train.py` entry point (it trains four
> stages in series, ~80s on CPU), but `python3 generate.py a` takes a **letter** and writes
> `out.wav` instead of printing words. See its own README for the four-region walkthrough.

> This project uses **pyenv**, pinned to **Python 3.13.3** via [`.python-version`](.python-version)
> (run `pyenv install 3.13.3` once if needed). The old `.venv/` is not used.

## Use in a Jupyter notebook

The quickest tour is [`demo.ipynb`](demo.ipynb): it trains all four architectures in one
kernel, side by side, and prints a summary table. To do it by hand:

Start the notebook from the repo root (`jupyter lab` or `jupyter notebook`). Each model
folder uses flat imports (`from model import ...`), so add the folder you want to
`sys.path` first.

> **One architecture per kernel.** All model folders share module names
> (`model.py`, `config.py`, …). To switch architectures, **restart the kernel** so the
> right modules get imported (the demo notebook clears `sys.modules` instead).

**Train from a cell** (simplest — just run the script):

```python
!cd models/qwen3 && python train.py      # or models/qwen3_5, models/gemma4, or models/deepseek3
```

**Or train inline** (handy for tweaking hyperparameters live):

```python
import sys, torch
sys.path.insert(0, "models/qwen3")               # pick ONE: models/qwen3 / qwen3_5 / gemma4 / deepseek3
from config import ModelConfig
from model import TinyQwen                         # TinyQwen35 / TinyGemma / TinyDeepSeek in the others
from tokenizer import CharTokenizer

tok = CharTokenizer.from_file("data/temiz_renkler.txt")
data = torch.tensor(tok.encode(open("data/temiz_renkler.txt", encoding="utf-8").read()))

cfg = ModelConfig(vocab_size=tok.vocab_size)
model = TinyQwen(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

block = 16
for step in range(1, 2001):
    ix = torch.randint(len(data) - block - 1, (64,))
    x = torch.stack([data[i:i+block] for i in ix])
    y = torch.stack([data[i+1:i+1+block] for i in ix])
    _, loss = model(x, y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        print(step, round(loss.item(), 3))

torch.save({"model": model.state_dict(), "chars": tok.chars, "cfg": cfg}, "models/qwen3/tiny_qwen.pt")
```

**Load a trained checkpoint and generate colors:**

```python
import sys, torch
sys.path.insert(0, "models/qwen3")               # match the architecture of the checkpoint
from model import TinyQwen
from tokenizer import CharTokenizer

ckpt = torch.load("models/qwen3/tiny_qwen.pt", map_location="cpu", weights_only=False)
tok = CharTokenizer(ckpt["chars"])
model = TinyQwen(ckpt["cfg"]); model.load_state_dict(ckpt["model"]); model.eval()

start = torch.full((10, 1), tok.eos_id, dtype=torch.long)   # every word starts at EOS/newline
out = model.generate(start, max_new_tokens=model.cfg.max_seq_len,
                     temperature=0.8, eos_id=tok.eos_id)     # stops each row at EOS
for row in out.tolist():
    print(tok.decode(row[1:]).split("\n")[0])
```

Checkpoint paths and model classes per folder:

| Folder            | Model class    | Checkpoint                          |
| ----------------- | -------------- | ----------------------------------- |
| `models/qwen3`     | `TinyQwen`     | `models/qwen3/tiny_qwen.pt`         |
| `models/qwen3_5`   | `TinyQwen35`   | `models/qwen3_5/tiny_qwen35.pt`     |
| `models/gemma4`    | `TinyGemma`    | `models/gemma4/tiny_gemma.pt`       |
| `models/deepseek3` | `TinyDeepSeek` | `models/deepseek3/tiny_deepseek.pt` |

## Results (toy run, CPU)

The color list is tiny (~35 words), so every model drops from the uniform baseline loss
(`ln 29 ≈ 3.37`) to ~0.15 and mostly reproduces real colors, with the occasional plausible
blend (`veflatun`, `kiremit`, `camgöbeği`):

| Model       | Params             | Final loss | Sample colors                   |
| ----------- | ------------------ | ---------- | ------------------------------- |
| Qwen3       | ~20k               | ~0.17      | vişne, mor, mavi, camgöbeği     |
| Qwen3.5     | ~42k               | ~0.14      | haki, mavi, bej, yavruağzı      |
| Gemma       | ~63k               | ~0.15      | eflatun, camgöbeği, krem, yeşil |
| DeepSeek-V3 | ~48k (~36k active) | ~0.17      | turkuaz, mor, gri, altın        |

## The architectures in one paragraph each

**Qwen3 (dense).** A standard pre-norm decoder. Each block does
`x += attention(norm(x)); x += mlp(norm(x))`. Attention uses Grouped-Query Attention
(fewer key/value heads than query heads), applies RMSNorm to per-head queries and keys
(**QK-Norm**) and then **RoPE**, and the MLP is **SwiGLU**. See [`models/qwen3/`](models/qwen3/).

**Qwen3.5 (hybrid).** Same skeleton, but most layers replace softmax attention with
**Gated DeltaNet** — a linear-attention layer that keeps one fixed-size memory matrix and
updates it token by token with the _gated delta rule_ (decay gate + write gate + error
correction). Only every 4th layer keeps full attention. See
[`models/qwen3_5/gated_deltanet.py`](models/qwen3_5/gated_deltanet.py).

**Gemma.** Normalizes **before and after** each sub-layer ("sandwich norm"), interleaves
**5 local sliding-window layers : 1 global layer**, uses a small RoPE base for local layers
and a large one for global, swaps SwiGLU for **GeGLU**, scales embeddings by
`sqrt(hidden_size)`, and adds small **per-layer embeddings**. See [`models/gemma4/`](models/gemma4/).

**DeepSeek-V3 (sparse).** Swaps both halves of the block. Attention becomes
**MLA**: each token is compressed into a tiny **KV latent** and every head's K/V
are re-expanded from it (only the latent would ever be cached), with position
carried by a few **decoupled RoPE** dims. The MLP becomes **MoE**: a sigmoid
router sends each token to its **top-2** of 4 small experts (plus one always-on
shared expert), and load is balanced **aux-loss-free** by nudging a per-expert
selection bias after every step. See [`models/deepseek3/`](models/deepseek3/).

**ACE-Step v1.5 (the outlier).** Not a single LM and not the colors task — it is a
**two-brain audio pipeline**, so here each Turkish letter is a _tag_ whose "song" is a tiny
waveform. A low-resolution autoregressive **planner LM** (the reused TinyQwen) writes a coarse
**5Hz code** blueprint; an **FSQ** bridge turns those discrete codes into a continuous "source
latent"; a **diffusion DiT** denoises noise → **25Hz latent** in a few **flow-matching** steps
(self-attention for time coherence + cross-attention onto the tag and skeleton); and a small
**Oobleck VAE** decodes the latent to a **waveform**. Run `python3 generate.py a` (not a
count) — it traces the shape through all four regions and writes `out.wav`. See
[`acestep/`](acestep/).
