// The forward pass of model/gpt.py in plain JavaScript, with a KV cache.
(function (root) {
  "use strict";

  function halfToFloat(h) {
    const sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 31, frac = h & 1023;
    if (exp === 0) return sign * frac * 2 ** -24;
    if (exp === 31) return frac ? NaN : sign * Infinity;
    return sign * (1 + frac / 1024) * 2 ** (exp - 15);
  }

  // out = W x + b, where W has shape (rows, cols)
  function linear(w, x, b) {
    const [rows, cols] = w.shape, d = w.data, out = new Float32Array(rows);
    for (let r = 0, p = 0; r < rows; r++) {
      let sum = b ? b.data[r] : 0;
      for (let c = 0; c < cols; c++) sum += d[p++] * x[c];
      out[r] = sum;
    }
    return out;
  }

  function layerNorm(x, w, b) {
    const n = x.length, out = new Float32Array(n);
    let mean = 0, variance = 0;
    for (const v of x) mean += v;
    mean /= n;
    for (const v of x) variance += (v - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * scale * w.data[i] + b.data[i];
    return out;
  }

  function softmax(scores) {
    let max = -Infinity, sum = 0;
    for (const s of scores) if (s > max) max = s;
    const out = new Float32Array(scores.length);
    for (let i = 0; i < out.length; i++) sum += out[i] = Math.exp(scores[i] - max);
    for (let i = 0; i < out.length; i++) out[i] /= sum;
    return out;
  }

  class GPT {
    constructor(model) {
      this.config = model.config;
      this.chars = model.chars;
      this.ids = new Map(model.chars.map((c, i) => [c, i]));
      const raw = atob(model.weights);
      this.t = {};
      for (const [name, { shape, offset }] of Object.entries(model.tensors)) {
        const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
        for (let i = 0; i < data.length; i++) {
          const p = 2 * (offset + i);
          data[i] = halfToFloat(raw.charCodeAt(p) | (raw.charCodeAt(p + 1) << 8));
        }
        this.t[name] = { shape, data };
      }
      this.reset();
    }

    reset() {
      this.history = [];
      this.cache = Array.from({ length: this.config.num_blocks }, () =>
        Array.from({ length: this.config.num_heads }, () => ({ q: [], k: [], v: [] })));
    }

    attention(x, block) {
      const { model_dim, num_heads } = this.config, size = model_dim / num_heads;
      const joined = new Float32Array(model_dim);
      const base = `transformer_blocks.${block}.attention.`;
      for (let h = 0; h < num_heads; h++) {
        const head = `${base}att_heads.${h}.`, cache = this.cache[block][h];
        const q = linear(this.t[head + "query_gen.weight"], x);
        if (this.keepQueries) cache.q.push(q);
        cache.k.push(linear(this.t[head + "key_gen.weight"], x));
        cache.v.push(linear(this.t[head + "value_gen.weight"], x));
        // Only earlier tokens are in the cache, so no causal mask is needed.
        const weights = softmax(cache.k.map((k) => {
          let dot = 0;
          for (let i = 0; i < size; i++) dot += q[i] * k[i];
          return dot / Math.sqrt(size);
        }));
        cache.v.forEach((v, t) => {
          for (let i = 0; i < size; i++) joined[h * size + i] += weights[t] * v[i];
        });
      }
      return linear(this.t[base + "output_proj.weight"], joined);
    }

    // Feed one token; returns the logits for the next one.
    step(token) {
      // Positions are learned and end at context_length. When the window is full,
      // keep the newer half and rebuild the cache from it.
      if (this.history.length === this.config.context_length) {
        const kept = this.history.slice(-this.config.context_length / 2);
        this.reset();
        for (const id of kept) this.step(id);
      }
      const t = this.t, dim = this.config.model_dim, pos = this.history.length;
      this.history.push(token);
      const x = new Float32Array(dim);
      for (let i = 0; i < dim; i++) {
        x[i] = t["word_embeddings.weight"].data[token * dim + i] +
               t["position_embeddings.weight"].data[pos * dim + i];
      }
      for (let b = 0; b < this.config.num_blocks; b++) {
        const p = `transformer_blocks.${b}.`, mlp = p + "linear_network.";
        const att = this.attention(layerNorm(x, t[p + "first_norm.weight"], t[p + "first_norm.bias"]), b);
        for (let i = 0; i < dim; i++) x[i] += att[i];
        const up = linear(t[mlp + "up_projection.weight"],
          layerNorm(x, t[p + "second_norm.weight"], t[p + "second_norm.bias"]), t[mlp + "up_projection.bias"]);
        for (let i = 0; i < up.length; i++) if (up[i] < 0) up[i] = 0;
        const down = linear(t[mlp + "down_projection.weight"], up, t[mlp + "down_projection.bias"]);
        for (let i = 0; i < dim; i++) x[i] += down[i];
      }
      return linear(t["vocab_projection.weight"],
        layerNorm(x, t["final_norm.weight"], t["final_norm.bias"]), t["vocab_projection.bias"]);
    }

    // Run a whole prompt and also return every attention matrix, for web/explainer.
    inspect(ids) {
      this.keepQueries = true;
      this.reset();
      let logits;
      for (const id of ids) logits = this.step(id);
      const scale = Math.sqrt(this.config.model_dim / this.config.num_heads);
      const attention = this.cache.map((heads) => heads.map(({ q, k }) => {
        const scores = q.map((a) => k.map((b) => a.reduce((sum, v, i) => sum + v * b[i], 0)));
        const scaled = scores.map((row) => row.map((v) => v / scale));
        const masked = scaled.map((row, r) => row.map((v, c) => (c > r ? -Infinity : v)));
        return { scores, scaled, masked, softmax: masked.map((row) => Array.from(softmax(row))) };
      }));
      this.keepQueries = false;
      return { logits, attention };
    }

    encode(text) { return [...text].filter((c) => this.ids.has(c)).map((c) => this.ids.get(c)); }

    sample(logits, temperature, random = Math.random) {
      const probs = softmax(logits.map((l) => l / temperature));
      let r = random();
      for (let i = 0; i < probs.length; i++) if ((r -= probs[i]) < 0) return i;
      return probs.indexOf(Math.max(...probs));
    }
  }

  root.GPT = GPT;
})(globalThis);
