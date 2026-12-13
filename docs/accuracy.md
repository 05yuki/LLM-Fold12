# Accuracy and retrieval checks

[Serving benchmarks](benchmarks.md) measure speed and capacity. The checks below measure different properties.
For exact weight reconstruction and KV rounding, see [precision](precision.md).

## Gemma 4 26B-A4B-it

The same 214-token assistant turn was scored with the chat template.
The reference used Hugging Face Transformers in BF16 on CPU. Serving used four V100 GPUs with FP16 activations.

| Configuration | KV | NLL (nats/token) | Perplexity |
|---|---|---:|---:|
| Transformers reference | BF16 | 2.7157 | 15.12 |
| Stock 1Cat-vLLM, eager | FP16 | 2.7160 | 15.12 |
| p12 weights, eager | FP16 | 2.7078 | 15.00 |
| p12 weights, eager | p12-KV | 2.7015 | 14.90 |
| p12 weights, compiled, 131K context | p12-KV | 2.7119 | 15.06 |

In eager mode, switching to packed KV changed per-token log probabilities by +0.0063 on average.
The mean absolute change was 0.0696 and the maximum was 0.6542.
Across 30 layers, unpacked KV matched the BF16-rounded inputs with zero escape drops.
This comparison covers one response.

The stock baseline used eager mode because of an [SM70 in-place MoE issue](https://github.com/1CatAI/1Cat-vLLM/issues/1664).
With the affected compiler path, perplexity reached 21.7 million on the templated prompt and 525,000 on raw text.
On a separate 58-token reply, disabling in-place output gave NLL 2.7016 versus 2.6848 in eager mode.
LLM-Fold12 disables that path under Inductor.

For the serving check, set `SERVED_NAME=gemma-4-26b` when launching this model. Use a separate terminal:

```bash
python3 tools/repro/ppl_check.py --url http://127.0.0.1:8000 --model gemma-4-26b
```

## Paired NLL on Gemma 4 31B-it

The four-V100 runs scored 24 untemplated passages (16,336 tokens).
Use these scores to compare configurations on the same text.

| Configuration | Token-weighted NLL (nats/token) |
|---|---:|
| Raw FP16 KV | 7.5389 |
| p12-KV with MTP3 | 7.5455 |

The pooled difference was +0.0066 nats/token. The comparison includes a change in speculative decoding.
It cannot isolate the effect of packing KV.

[`nll_eval.py`](../tools/repro/nll_eval.py) reports two differences:

- `delta_nll` subtracts the two total negative log likelihoods after dividing each by its own token count.
- `piece_mean_delta` averages the paired differences with equal weight per passage.
  The reported standard error (0.0250) and z score (+0.35) refer to this passage-level statistic.
  A small z score does not establish equivalence.

Run the first command against the reference server. Restart with the candidate settings before running the next two commands.
Use the same checkpoint and tokenizer for both runs.

```bash
python3 tools/repro/nll_eval.py score --out reference.json
```

```bash
python3 tools/repro/nll_eval.py score --out candidate.json
python3 tools/repro/nll_eval.py compare reference.json candidate.json
```

## Qwen4-35B-A3B

These four-V100 runs used `MTP=0` and `MEM_GUARD=1`.
The corpus used 12 Japanese passages of 500 characters and 12 English passages of 1,000 characters.
The current scoring script takes up to 1,600 characters per passage in both languages.
Its default corpus therefore differs from this experiment.

The baseline disabled both `YUZURI_1CAT_QSA_HEAD_PAD` and `YUZURI_1CAT_P12_MOE_FAST_H16`.
The last three rows used `UTIL=0.89`. The NLL column reports pooled scores.
The paired difference and standard error give each passage equal weight.

| Configuration | Chunk | NLL | Paired difference | SE | z |
|---|---:|---:|---:|---:|---:|
| Baseline pair 1 | 1024 | 1.894207 → 1.894688 | +0.000834 | 0.003178 | +0.26 |
| Baseline pair 2 | 1024 | 1.897586 → 1.894359 | −0.003154 | 0.003638 | −0.87 |
| QSA head padding only | 1024 | 1.895398 | +0.001380 | 0.002942 | +0.47 |
| Fast H16 MoE only | 1024 | 1.897360 → 1.898695 | +0.001564 | 0.003858 | +0.41 |
| Both | 1024 | 1.899976 | +0.002939 | 0.003957 | +0.74 |
| Both | 4096 | 1.897232 | +0.000170 | 0.003691 | +0.05 |

The English subset of baseline pair 1 had a paired difference of +0.005018 (z = +1.54).
A repeat of the padding-only run gave z = −0.12.
With both hooks and a 4096-token chunk, z was −0.04 for Japanese and +0.16 for English.

## Long-context retrieval

[`ruler_eval.py`](../tools/repro/ruler_eval.py) implements two RULER-style checks per target length.
MK-NIAH searches the reply for four expected passkeys. VT-5hop checks for the expected final value.
Each table row covers one prompt per task. Times are in seconds.

| Model and settings | Target | MK-NIAH tokens | Keys found | Time | VT tokens | VT match | Time |
|---|---:|---:|---:|---:|---:|---|---:|
| Gemma 4 31B-it, p12-KV, MTP3 | 16K | 16,255 | 4/4 | 14.4 | 16,216 | Yes | 16.4 |
| Gemma 4 31B-it, p12-KV, MTP3 | 64K | 65,392 | 4/4 | 79.0 | 65,353 | Yes | 82.5 |
| Qwen4-35B-A3B, 512K, MTP3, GPU tier | 32K | 32,654 | 4/4 | 8.0 | 32,606 | Yes | 6.0 |
| Qwen4-35B-A3B, 512K, MTP3, CPU overflow | 128K | 130,935 | 4/4 | 52.7 | 130,887 | Yes | 49.4 |

The runs reported zero cached tokens. The pass criteria check only the reply text.
The script records missing cache counts as zero. Check server-side cache reporting before interpreting a result as cold.

For Gemma with `CTX=86016`, run the following against the active server.
For the 512K Qwen4 configuration, substitute `--lengths 32K,128K`.

```bash
python3 tools/repro/ruler_eval.py --url http://127.0.0.1:8000 --lengths 16K,64K
```
