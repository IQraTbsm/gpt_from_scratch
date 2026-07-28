# Character-Level GPT from Scratch

A minimal, from-scratch implementation of a GPT-style Transformer in PyTorch, trained to predict the next character on Shakespeare text. Built step by step to understand every piece of the architecture, not just use it.

## What it does

Given some text, the model predicts the next character — one at a time. Trained repeatedly on this simple task, it learns patterns in language: spelling, punctuation, dialogue structure, and short phrase patterns.

## Core concepts

- **Tokenization** — every unique character in the text is mapped to an integer ID (`stoi`/`itos`), so raw text can be converted to numbers and back.

- **Batching** — random chunks of text are sampled as `(input, target)` pairs, where the target is the input shifted by one character (predict the next character at every position).

- **Self-attention** — each position produces a *query* ("what am I looking for"), a *key* ("what do I contain"), and a *value* ("what I offer if attended to"). Dot-producting query against key gives relevance scores between every pair of positions.

- **Causal masking** — future positions are blocked (set to `-inf` before softmax) so a position can only attend to itself and earlier positions — required so training matches how the model is actually used at generation time.

- **Multi-head attention** — several attention heads run in parallel, each free to learn a different kind of relationship, then their outputs are concatenated.

- **Feedforward layers** — a small per-position MLP that processes what attention gathered, since attention only mixes information, it doesn't compute with it.

- **Residual connections** (`x = x + sublayer(x)`) — give gradients a direct path backward through the network, making deep stacks of layers actually trainable. Without them, gradients vanish and early layers stop learning.

- **LayerNorm** — rescales values at each layer to keep training stable as the network gets deeper.

- **Position embeddings** — added alongside character embeddings so the model knows *where* in the sequence a character is, since attention has no built-in sense of order.

## Architecture flow

```
text → character IDs → token embedding + position embedding
     → [ attention → feedforward ] × N layers (with residuals + layernorm)
     → final layernorm → linear layer → next-character probabilities
```

## Results

| Model | Final loss | Sample output quality |
|---|---|---|
| Bigram (no attention, 1-char memory) | ~2.64 | Letter-pair statistics only, no real words |
| Full Transformer (attention + all components) | ~2.03 | Short real words, punctuation rhythm, dialogue-like structure |

## Reference

Based on Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY).
