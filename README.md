# Session 9 — GPT loss harness

`hidden = model(tokens)` → `logits = output_head(hidden)` → shifted cross-entropy, made
correct and observable. Full write-up and every printed check below is executed end-to-end
in [`harness.ipynb`](harness.ipynb) — this README pulls the real numbers out of that run.

**Model:** small GPT (`model.py`, vendored verbatim from Andrej Karpathy's
[nanoGPT](https://github.com/karpathy/nanoGPT), MIT license — see [`LICENSE-nanoGPT`](LICENSE-nanoGPT)),
`n_layer=4, n_head=4, n_embd=256, block_size=64`, GPT-2 BPE tokenizer (`tiktoken`,
`vocab_size=50257`), trained on tiny-Shakespeare (`data/shakespeare/`, ~302K train tokens).

**Deliberate choice: BPE over character-level.** nanoGPT's stock Shakespeare example tokenizes
character-by-character (65-token vocab). This harness uses GPT-2's BPE tokenizer instead
(50,257-token vocab, mostly whole words/word-pieces) specifically so Section 2's shift-verification
prints real, legible text — `' wave'`, `' sea'`, `' that'` as single tokens — rather than a stream
of individual letters, which makes an off-by-one far easier to eyeball and catch.

## Part 1

### 1. Tensor shapes

| tensor | shape | meaning |
|---|---|---|
| `tokens` | `(32, 64)` | B=32 independent sequences, T=64 tokens of context each |
| `hidden` | `(32, 64, 256)` | (B, T, C) — C=256=`n_embd`, hidden width at every position |
| `logits` | `(32, 64, 50257)` | (B, T, V) — V=50257=`vocab_size`, unnormalized score per token at every position |
| `logits[:, :-1]` | `(32, 63, 50257)` | drop the last position's prediction — there's no target for it |
| `tokens[:, 1:]` | `(32, 63)` | drop the first token — it's never anyone's target, only ever an input |
| `logits_flat` | `(2016, 50257)` | (B·(T-1), V) flattened for `cross_entropy` |
| `targets_flat` | `(2016,)` | (B·(T-1),) one target id per flattened row |

### 2. Shift verified via decoded strings

```
 pos  input token        -> target token         (target should be the NEXT input)
   0  ' you'             -> '\n'
   1  '\n'               -> 'A'
   2  'A'                -> ' wave'
   3  ' wave'            -> ' o'
   4  ' o'               -> "'"
   5  "'"                -> ' the'
   6  ' the'             -> ' sea'
   7  ' sea'             -> ','
   8  ','                -> ' that'
   9  ' that'            -> ' you'
  10  ' you'             -> ' might'
  11  ' might'           -> ' ever'
```
Reading down the two columns spells out real, consecutive Shakespeare text — the
"shift by one" is correct. This is exactly the check the assignment warns you can't do
safely with ids alone: a wall of integers hides an accidental double-shift or reversed
slice, decoded text doesn't.

### 3. Padding mask

Padded the tail of half a batch with a sentinel id and set those targets to `-1`
(`ignore_index`, the convention nanoGPT's own `GPT.forward` already uses).

- **Contributing tokens, no padding: 2016** (= 32·63)
- **Contributing tokens, padding masked: 1856** (dropped 160 padded positions)
- Loss counting pad positions as real targets: 10.7542
- Loss with padding masked: 10.8403

Caveat: the vendored `CausalSelfAttention` hardcodes `is_causal=True` with no `attn_mask`
parameter, so this masks padding out of the **loss** only, not out of attention keys — the
assignment's ask ("confirm the count of contributing tokens changes") is a loss-side
concern, which this covers.

### 4. Two documents packed, boundary masked

Concatenated two unrelated 30-token Shakespeare excerpts into one 60-token sequence and
masked the target at the doc1→doc2 boundary (the position that would otherwise supervise
the model to predict an unrelated document's opening from the previous one's ending).

- Loss with boundary **included** (untrained model): 10.9319
- Loss with boundary **masked** (untrained model): 10.9341

With an untrained model the numeric gap is tiny by construction — predictions are close
to uniform regardless of content, so dropping one term out of 59 barely moves the average.
**Revisited in Section 9 with the Part-2 trained model**, where the effect is real:

- Loss with boundary **included** (trained model): 5.8194
- Loss with boundary **masked** (trained model): 5.8181
- Per-token loss **at** the fake boundary: **5.8974**
- Per-token loss averaged over **every other** position: 5.8181

Once the model has learned real structure, the boundary position is measurably harder to
predict than a typical in-document position (5.90 vs 5.82) — exactly the "false
correlation" masking exists to prevent.

### 5. Perplexity sanity check

- Untrained loss: 10.8423 (`ln(vocab_size)` = 10.8249)
- **Untrained perplexity: 51,139.8**
- `vocab_size`: 50,257
- Ratio perplexity / vocab_size: **1.018** — sits right next to vocab size, as expected for
  a freshly-initialized model whose output is close to uniform.

### 6. Tied vs. untied output head parameters

- Tied (nanoGPT default, `wte.weight is lm_head.weight`): **16,041,728** params
- Untied (independent copy of the head matrix): **28,907,520** params
- Difference: **12,865,792** = `vocab_size * n_embd` = 50257 × 256 = 12,865,792 — exact match.

### 7. Chunked vs. ordinary cross-entropy: peak memory

No CUDA on this machine, so peak memory is process peak RSS (`resource.getrusage`), each
variant measured in its own subprocess (macOS can't reset that peak mid-process). Both
compute the identical loss (`10.838078`) over one flattened `(2016, 50257)` batch +
`.backward()`; the chunked version (hand-written, `chunk_size=256`) never materializes more
than one chunk's logits/softmax buffer at a time.

- **Ordinary peak RSS: 1504.37 MB**
- **Chunked peak RSS: 994.11 MB**
- **Ratio (ordinary/chunked): 1.513**

(Process peak RSS is inherently a bit noisy run to run — an earlier run measured 1799/994/1.81 —
but the conclusion is stable: chunking meaningfully cuts peak memory every time.)

## Part 2 — a second head for `t+2`

Same transformer body, two independent linear heads reading the same `hidden`: `head1`
predicts `t+1` as usual, a new untied `head2` predicts `t+2`. Trained 350 iterations on CPU.

- **loss1 (t+1): 10.8422 → 5.9656**
- **loss2 (t+2): 11.0203 → 6.1843**
- sum: 21.8625 → 12.1499
- gap (loss2 − loss1): 0.1781 → 0.2187 (**widened** over training)

`loss2` stays above `loss1` for the entire run, and the gap doesn't close — predicting two
tokens ahead is a strictly harder task than predicting the very next one (more branching
possibilities sit in between), so even as the shared representation improves, the head
solving the harder problem keeps a persistent disadvantage. See
[`training_logs/part2_training.log`](training_logs/part2_training.log) for the full
per-iteration log and [`training_logs/part2_loss_curve.png`](training_logs/part2_loss_curve.png)
for the plot.

## Logs

Every number in this README is printed by `harness.ipynb` itself (see its saved cell
outputs) and also written out as a plain-text transcript in
[`training_logs/harness_run.log`](training_logs/harness_run.log) — the full run, Section 1
through the Part 2/Section 9 summary, in one file, independent of the notebook. Part 2's
per-iteration losses additionally get their own focused log,
[`training_logs/part2_training.log`](training_logs/part2_training.log).

## Repo layout

```
harness.ipynb                    the whole deliverable above, executed top-to-bottom with outputs saved
model.py                         vendored verbatim from nanoGPT
mem_test.py                      the peak-memory subprocess script, written out by the notebook (Section 7)
data/shakespeare/                 prepare.py + prepared train.bin/val.bin
training_logs/harness_run.log      full plain-text transcript of every section (Part 1 + Part 2)
training_logs/part2_training.log   Part 2's per-iteration loss1/loss2/sum log
training_logs/part2_loss_curve.png Part 2's loss plot
```

## Reproduce

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace harness.ipynb --ExecutePreprocessor.timeout=3600
```
