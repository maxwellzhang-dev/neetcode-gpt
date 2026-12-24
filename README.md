# My GPT — Built from Scratch

> Assembled from the NeetCode ML course on [NeetCode.io](https://neetcode.io)
> Built by **Zhang Dingpu** on October 4, 2026

Every file in this project is code I wrote and submitted while completing the NeetCode ML course.
The problems progressively build from gradient descent fundamentals all the way to a working GPT.

## Project Structure

```
model/          Attention, Transformer, GPT architecture
  attention.py             Self-attention head
  multi_head_attention.py  Multi-headed attention
  transformer.py           Transformer block
  gpt.py                   GPT model
  normalization.py         Layer normalization
  batch_normalization.py   Batch normalization
  rms_normalization.py     RMS normalization
  embeddings.py            Word embeddings
  positional_encoding.py   Positional encoding
  kv_cache.py              KV-Cache for fast inference
  grouped_query_attention.py  Grouped query attention

data/           Data pipeline
  tokenizer.py                BPE tokenizer
  vocab.py                    Character-level vocabulary
  loader.py                   Batched training data loader
  dataset.py                  GPT dataset preparation
  nlp_preprocessing.py        NLP preprocessing
  tokenizer_utils.py          Tokenization edge cases

train.py        GPT training loop
generate.py     Text generation

foundations/    Neural network primitives built from scratch
  neuron.py, backprop.py, mlp.py, activations.py, loss.py,
  training_loop.py, dead_relu_detector.py, ...
```

## Quick Start

```bash
pip install -r requirements.txt
python demo.py generate --prompt "ROMEO:"   # sample from the included model
python demo.py train                        # retrain it (downloads about 1 MB of text)
```

`train.py` and `generate.py` are the course solutions; they define classes and print nothing on their own.

## Demo

**Live: [see inside the model](https://maxwellzhang-dev.github.io/neetcode-gpt/web/explainer/) · [write text with it](https://maxwellzhang-dev.github.io/neetcode-gpt/web/)**

![Attention and next-character probabilities of the trained model](docs/explainer.png)

- **`web/index.html`** writes text from your opening. It works when opened straight from disk.
- **`web/explainer/`** shows every attention head and the next-character probabilities. It has to be served:
  `python -m http.server --directory web`, then open <http://localhost:8000/explainer/>.

Both run the model in the browser with the same plain JavaScript (`web/gpt.js`), so there is no backend.

It is a character-level model with 824,385 parameters (4 blocks, 4 heads, 128-character context), trained on
Tiny Shakespeare for 5,000 steps on a laptop CPU. Validation loss falls from 4.219 to 1.546 (training loss 1.231).
The output has the shape of a play but mostly makes no sense, and the model cannot answer questions.

`demo.py` uses the course's `GPT` layers, vocabulary and training loop without changing them, and adapts three things
that the graded versions fix in place for reproducible answers:

- `GPT.forward` rounds its logits. `round()` has zero gradient, so the model could not learn.
- Every attention head and block is seeded with 0, so they all start out identical. The demo initializes them separately.
- Dropout is reseeded on every forward pass, so the demo switches it off.

The BPE tokenizer and grouped-query attention are separate course exercises that the demo does not use.

The explainer's interface is adapted from [Transformer Explainer](https://github.com/poloclub/transformer-explainer)
(Georgia Tech, MIT License, see `explainer/LICENSE`), with GPT-2 replaced by this model. Its source is in `explainer/`;
rebuild it with `npm ci --legacy-peer-deps && npm run build`.

```bash
python -m unittest tests.test_demo          # needs Node; checks the browser model against PyTorch
```

## Course

This project was built by completing the [NeetCode ML Course](https://neetcode.io/practice?tab=coreSkills&topic=Machine+Learning):
- Math Foundations (gradient descent, activations, loss functions)
- Neural Networks from scratch (neuron, backprop, MLP)
- PyTorch fundamentals
- NLP pipeline (embeddings, tokenization, attention)
- Transformer architecture
- GPT model + text generation
