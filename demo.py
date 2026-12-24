"""Train the course GPT on Shakespeare, sample from it, and export it for web/.

    python demo.py train       # train, then save demo_model.pt and web/model.js
    python demo.py generate --prompt "ROMEO:"

The course files are used unchanged. DemoGPT adapts what the graded versions fix
in place for reproducible answers:
  * GPT.forward rounds its logits, and round() has zero gradient, so nothing trains.
  * Every head and block is seeded with 0, so all of them start out identical.
  * Dropout is reseeded on each forward pass, so it is switched off here.
"""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.vocab import Solution as Vocab
from model.gpt import GPT
from train import Solution as Trainer

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus" / "tinyshakespeare.txt"
CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CHECKPOINT = ROOT / "demo_model.pt"
WEB_MODEL = ROOT / "web" / "model.js"


class DemoGPT(GPT):
    def __init__(self, vocab_size, context_length, model_dim, num_blocks, num_heads, seed=1337):
        super().__init__(vocab_size, context_length, model_dim, num_blocks, num_heads)
        torch.manual_seed(seed)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Dropout):
                module.p = 0.0

    def forward(self, context):
        positions = torch.arange(context.shape[1], device=context.device)
        x = self.word_embeddings(context) + self.position_embeddings(positions)
        return self.vocab_projection(self.final_norm(self.transformer_blocks(x)))


def load_corpus():
    if not CORPUS.exists():
        CORPUS.parent.mkdir(exist_ok=True)
        print(f"Downloading {CORPUS_URL}")
        urllib.request.urlretrieve(CORPUS_URL, CORPUS)
    return CORPUS.read_text(encoding="utf-8")


@torch.no_grad()
def evaluate(model, data, context_length, batches=20, batch_size=64):
    """Mean loss over random windows; the same windows every time."""
    rng = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(batches):
        starts = torch.randint(len(data) - context_length, (batch_size,), generator=rng)
        x = torch.stack([data[i:i + context_length] for i in starts])
        y = torch.stack([data[i + 1:i + 1 + context_length] for i in starts])
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    return total / batches


@torch.no_grad()
def generate(model, context, new_tokens, context_length, temperature=0.8, seed=None):
    """Yield sampled token ids one at a time."""
    rng = torch.Generator()
    rng.manual_seed(seed) if seed is not None else rng.seed()
    for _ in range(new_tokens):
        logits = model(context[:, -context_length:])[:, -1, :] / temperature
        token = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=rng)
        context = torch.cat((context, token), dim=1)
        yield token.item()


def export_web(state, meta):
    """Write the float16 weights as a script, so web/index.html also opens from disk."""
    tensors, chunks, offset = {}, [], 0
    for name, tensor in state.items():
        tensors[name] = {"shape": list(tensor.shape), "offset": offset}
        offset += tensor.numel()
        chunks.append(tensor.half().numpy().astype("<f2").tobytes())
    payload = {**meta, "tensors": tensors, "weights": base64.b64encode(b"".join(chunks)).decode()}
    WEB_MODEL.parent.mkdir(exist_ok=True)
    WEB_MODEL.write_text("globalThis.GPT_MODEL = " + json.dumps(payload) + ";\n", encoding="utf-8")


def cmd_train(args):
    text = load_corpus()
    vocab = Vocab()
    stoi, itos = vocab.build_vocab(text)
    data = torch.tensor(vocab.encode(text, stoi))
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    config = dict(vocab_size=len(stoi), context_length=args.context, model_dim=args.dim,
                  num_blocks=args.blocks, num_heads=args.heads)
    model = DemoGPT(**config)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} parameters, {len(train_data):,} training characters")
    print(f"validation loss before training: {evaluate(model, val_data, args.context):.3f}")

    # The course training loop is silent, so report progress from a forward hook.
    start, step = time.time(), 0

    def progress(*_):
        nonlocal step
        step += 1
        if step % 250 == 0:
            print(f"step {step}/{args.steps}  {time.time() - start:.0f}s", flush=True)

    hook = model.register_forward_hook(progress)
    Trainer().train(model, train_data, args.steps, args.context, args.batch, args.lr)
    hook.remove()

    # Measure the float16 weights, because those are the ones that get saved.
    state = {k: v.half() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    train_loss = evaluate(model, train_data, args.context)
    val_loss = evaluate(model, val_data, args.context)
    print(f"train loss {train_loss:.3f}, validation loss {val_loss:.3f}")

    meta = dict(config=config, chars=[itos[i] for i in range(len(itos))], params=params,
                steps=args.steps, train_loss=round(train_loss, 3), val_loss=round(val_loss, 3))
    torch.save({"state": state, "meta": meta}, CHECKPOINT)
    export_web(state, meta)
    print(f"saved {CHECKPOINT.name} and web/{WEB_MODEL.name}")


def load_model():
    if not CHECKPOINT.exists():
        raise SystemExit("No demo_model.pt yet. Run: python demo.py train")
    saved = torch.load(CHECKPOINT, weights_only=True)
    model = DemoGPT(**saved["meta"]["config"])
    model.load_state_dict(saved["state"])
    return model.eval(), saved["meta"]


def cmd_generate(args):
    model, meta = load_model()
    chars = meta["chars"]
    unknown = sorted(set(args.prompt) - set(chars))
    if not args.prompt or unknown:
        raise SystemExit(f"The prompt must be non-empty and use only the training characters. Unsupported: {unknown}")
    context = torch.tensor([[chars.index(c) for c in args.prompt]])
    print(args.prompt, end="", flush=True)
    for token in generate(model, context, args.length, meta["config"]["context_length"],
                          args.temperature, args.seed):
        print(chars[token], end="", flush=True)
    print()


def positive(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and run the course GPT.")
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--steps", type=int, default=5000)
    t.add_argument("--context", type=int, default=128)
    t.add_argument("--dim", type=int, default=128)
    t.add_argument("--blocks", type=int, default=4)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.set_defaults(run=cmd_train)
    g = commands.add_parser("generate")
    g.add_argument("--prompt", default="ROMEO:")
    g.add_argument("--length", type=int, default=400)
    g.add_argument("--temperature", type=positive, default=0.8)
    g.add_argument("--seed", type=int)
    g.set_defaults(run=cmd_generate)
    args = parser.parse_args()
    args.run(args)
