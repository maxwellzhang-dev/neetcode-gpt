"""Checks for demo.py and web/. Needs demo_model.pt, web/model.js and Node.

    python -m unittest tests.test_demo
"""
import json
import subprocess
import unittest

import torch

import demo

RUN_JS = """
const fs = require('fs'), vm = require('vm');
for (const f of ['web/model.js', 'web/gpt.js']) vm.runInThisContext(fs.readFileSync(f, 'utf8'));
const ids = JSON.parse(fs.readFileSync(0)), gpt = new GPT(GPT_MODEL);
console.log(JSON.stringify(ids.map(i => Array.from(gpt.step(i)))));
"""

INSPECT_JS = RUN_JS.replace("ids.map(i => Array.from(gpt.step(i)))",
                            "gpt.inspect(ids).attention.map(b => b.map(h => h.softmax))")


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.meta = demo.load_model()
        cls.ctx = cls.meta["config"]["context_length"]

    def ids(self, n):
        text = ("ROMEO:\nBut, soft! what light through yonder window breaks?\n" * 9)[:n]
        return [self.meta["chars"].index(c) for c in text]

    def js(self, ids, script=RUN_JS):
        out = subprocess.run(["node", "-e", script], input=json.dumps(ids), cwd=demo.ROOT,
                             capture_output=True, text=True, check=True).stdout
        return torch.tensor(json.loads(out))

    @torch.no_grad()
    def test_browser_matches_python_for_a_full_window(self):
        ids = self.ids(self.ctx)
        diff = (self.model(torch.tensor([ids]))[0] - self.js(ids)).abs().max().item()
        print(f"largest logit difference: {diff:.6f}")
        self.assertLess(diff, 1e-3)

    @torch.no_grad()
    def test_browser_keeps_the_newer_half_when_the_window_is_full(self):
        ids = self.ids(self.ctx + 1)
        want = self.model(torch.tensor([ids[self.ctx // 2:]]))[0, -1]
        self.assertLess((want - self.js(ids)[-1]).abs().max().item(), 1e-3)

    @torch.no_grad()
    def test_explainer_attention_matches_python(self):
        ids = self.ids(18)
        want, hooks = [], []
        for block in self.model.transformer_blocks:
            for head in block.attention.att_heads:
                def save(head, args, _):
                    q, k = head.query_gen(args[0]), head.key_gen(args[0])
                    scores = q @ k.transpose(1, 2) / k.shape[-1] ** 0.5
                    mask = torch.ones(len(ids), len(ids)).triu(1).bool()
                    want.append(scores.masked_fill(mask, float("-inf")).softmax(-1)[0])
                hooks.append(head.register_forward_hook(save))
        self.model(torch.tensor([ids]))
        for hook in hooks:
            hook.remove()
        got = self.js(ids, INSPECT_JS).flatten(0, 1)
        self.assertLess((torch.stack(want) - got).abs().max().item(), 1e-4)

    def test_every_parameter_gets_a_gradient(self):
        model = demo.DemoGPT(**self.meta["config"])
        model(torch.tensor([self.ids(self.ctx)])).square().mean().backward()
        for name, p in model.named_parameters():
            self.assertGreater(p.grad.abs().max().item(), 0, name)

    def test_seed_makes_generation_repeatable(self):
        run = lambda: list(demo.generate(self.model, torch.tensor([self.ids(10)]), 20, self.ctx, seed=1))
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
