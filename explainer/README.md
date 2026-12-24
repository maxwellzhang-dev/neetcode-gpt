# Explainer

An adaptation of [Transformer Explainer](https://github.com/poloclub/transformer-explainer) by Aeree Cho, Grace C. Kim,
Alexander Karpekov, Alec Helbling, Jay Wang, Seongmin Lee, Benjamin Hoover and Polo Chau (MIT License, see `LICENSE`).

Changes from the original:

- GPT-2, ONNX Runtime and the GPT-2 tokenizer are replaced by the course model, run by `../web/gpt.js`.
- Text is split into characters, and only the last 12 are used so that the drawing stays readable.
- The step-by-step text is rewritten from my course notes. Sizes and formulas describe this model. The long article is replaced by a short page.
- Analytics, web fonts and CDN files are removed.

```bash
npm ci --legacy-peer-deps
npm run build      # writes ../web/explainer
```
