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

All 36 problems of the [NeetCode ML course](https://neetcode.io/practice/machine-learning), each linked to its solution:

| Stage | Problems |
| --- | --- |
| Math Foundations | [Gradient descent optimizer](foundations/gradient_descent.py) · [Activation functions](foundations/activations.py) · [Softmax function](foundations/softmax.py) · [Cross-entropy loss](foundations/loss.py) · [Linear regression forward pass](foundations/linear_regression.py) · [Linear regression training](foundations/linear_regression_training.py) |
| Build a Neural Net | [Single neuron forward pass](foundations/neuron.py) · [Backpropagation](foundations/backprop.py) · [Multi-layer backpropagation](foundations/multi_layer_backprop.py) · [MLP from scratch](foundations/mlp.py) · [Weight initialization](foundations/weight_init.py) |
| PyTorch | [PyTorch basics](foundations/pytorch_basics.py) · [Layer normalization](model/normalization.py) · [Batch normalization](model/batch_normalization.py) · [RMS normalization](model/rms_normalization.py) |
| Training | [Training loop](foundations/training_loop.py) · [Training diagnostics](foundations/training_diagnostics.py) · [Dead ReLU detector](foundations/dead_relu_detector.py) · [Digit classifier](foundations/digit_classifier.py) |
| NLP | [Word embeddings](model/embeddings.py) · [NLP preprocessing](data/nlp_preprocessing.py) · [Sentiment analysis](foundations/sentiment.py) · [Positional encoding](model/positional_encoding.py) |
| Attention & Transformers | [Self-attention head](model/attention.py) · [Multi-headed self-attention](model/multi_head_attention.py) · [Transformer block](model/transformer.py) |
| Build GPT | [BPE tokenizer](data/tokenizer.py) · [Character-level encode/decode](data/vocab.py) · [Tokenization edge cases](data/tokenizer_utils.py) · [Batched training data](data/loader.py) · [GPT dataset preparation](data/dataset.py) · [GPT model](model/gpt.py) · [GPT training loop](train.py) · [Text generation](generate.py) · [KV-Cache for fast inference](model/kv_cache.py) · [Grouped query attention](model/grouped_query_attention.py) |
