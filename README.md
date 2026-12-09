# Strict JSON tool-call generation with LoRA

Fine-tuning a small language model to turn a user request and a list of tool definitions into a **valid JSON array of tool calls**, with no explanations and no Markdown formatting, so that the output can be passed straight to `json.loads()`.

```
Tools:  [{"name": "binary_addition", "parameters": {...}}, ...]
Query:  Add the binary numbers '1011' and '1101'.
Output: [{"name": "binary_addition", "arguments": {"a": "1011", "b": "1101"}}]
```

We compare three models on the same held-out examples:

| model | training data |
|---|---|
| **Base** | none: `Qwen/Qwen2.5-0.5B-Instruct` as released |
| **A: generation only** | 500 generation examples (request + tools → JSON) |
| **B: generation + repair** | the same 500 requests: 250 as generation examples, 250 as *repair* examples (request + tools + an incorrectly formatted call → corrected JSON) |

A and B use exactly the same requests, number of examples, settings and seed, so the only difference is whether half of the examples are presented as repair.

## Repository layout

```
toolcall_lora.ipynb             all code: data preparation, training, evaluation, plots
requirements.txt
results/                        model outputs, scores and figures (created by section 2.5)
adapters/<condition>/           trained LoRA adapters + training_log.json (created by section 2.4)
data/                           dataset and splits (created by section 1, not committed)
models/                         base model weights (created by section 2.1, not committed)
```

## Setup

1. **Python environment** (Python 3.10+):

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Dataset access.** [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) is gated: open the dataset page while logged in to Hugging Face, accept the terms, then create a read token at https://huggingface.co/settings/tokens and log in:

   ```bash
   hf auth login
   ```

The dataset and the model are downloaded by the notebook itself (sections 1.1 and 2.1).

## Running

Open `toolcall_lora.ipynb` and run the sections in order:

| section | what it does | output |
|---|---|---|
| 1.1 | download the dataset | `data/xlam-function-calling-60k/` |
| 1.2–1.5 | 80 / 10 / 10 train / validation / test split | `data/splits/{train,validation,test}.jsonl` |
| 1.6 | fixed samples: 500 training rows, 300 validation rows, 500 test rows | `data/splits/{train_sample_500,val_eval_300,test_eval_500}.jsonl` |
| 1.7 | repair examples for condition B | `data/splits/{train_repair_250,train_gen_repair_500}.jsonl` |
| 2.1 | download `Qwen/Qwen2.5-0.5B-Instruct` | `models/Qwen2.5-0.5B-Instruct/` |
| 2.2 | LoRA configuration | |
| 2.3 | prompt template (chat format) and tokenization | |
| 2.4 | train A and B | `adapters/A_generation_only/`, `adapters/B_generation_repair/` |
| 2.5 | generate and score outputs for all three models, plots | `results/` |

Restart the kernel before section 2 if section 1 was run in the same session: section 2.2 sets a GPU memory limit that only takes effect before `torch` is imported.

**Test set discipline:** all development decisions (prompt wording, hyperparameters, epochs) are made on the validation sample (2.5.3). The test sample (2.5.4) is evaluated **once**, at the end. Generated outputs are cached in `results/`; delete a file there to regenerate it after retraining.

## Data

- **Dataset:** xLAM function-calling 60k (60,000 examples, each with a query, a list of available tools and the reference calls).
- **Split:** 80 / 10 / 10 (47,895 / 6,041 / 6,064 rows), stratified on the number of calls in the answer (1, 2, 3, 4+). Rows with an identical query are kept in the same split: about 1k queries appear more than once, usually with the same answer, so splitting them across train and test would leak answers into the test set.
- **Samples used:** 500 training rows (`train_sample_500`), 300 validation rows (`val_eval_300`) and 500 test rows (`test_eval_500`), each stratified the same way.
- **Repair examples:** the correct answer is corrupted in one of four ways, 62–63 rows each: single quotes instead of double quotes, a missing outer bracket, chatty text before/after the JSON, or numeric arguments written as strings. The target is always the original correct answer. Repair examples are built from training rows only.

## Model and training settings

| setting | value |
|---|---|
| model | `Qwen/Qwen2.5-0.5B-Instruct` |
| method | LoRA (`peft`), base weights frozen |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (8.8M trainable parameters, 1.75%) |
| loss | cross-entropy on the answer tokens only (prompt tokens masked) |
| epochs | 3 |
| learning rate | 2e-4, cosine schedule, 5% warmup |
| batch size | 1 × 8 gradient-accumulation steps (effective 8) |
| gradient checkpointing | on |
| max sequence length | 1,536 tokens (longer rows dropped, not truncated: 1 per training set) |
| precision | bf16 on GPUs that support it, fp32 otherwise |
| decoding (evaluation) | greedy, max 384 new tokens |
| random seed | 42 (splits, samples, corruptions, adapter initialisation, training) |

## Evaluation

The raw model output is scored as-is, with no cleanup:

| metric | passes when |
| :--- | :--- |
| **strict parse** | `json.loads(output)` succeeds |
| **valid call list** | the output is a JSON array of `{"name": ..., "arguments": {...}}` objects |
| **schema valid** | every function exists in the given tools, every argument exists for it, and its type matches |
| **exact match** | the calls equal the reference (order of parallel calls ignored) |
| **lenient match** | exact match after extracting the JSON array from surrounding text: is the content right even when the format is not |
| **tool selection F1** | multiset F1 over predicted vs. reference function names (ignoring arguments) |
| **field exact accuracy** | fraction of `(call_idx, tool, arg_key)` fields whose values match the reference exactly |
| **field soft similarity** | partial-credit field score using numeric tolerance (`abs(pred - ref) < 1e-6`) and normalized string similarity (`SequenceMatcher`) |

Each output is also assigned one outcome for error analysis (`correct`, `wrong call`, `schema error`, `not a call list`, `extra text`, `Markdown fence`, `invalid JSON`).

About 1% of the reference answers do not pass the schema check themselves, because of noise in the dataset (e.g. `"x": "math.pi / 2"` for a float argument), so exact match does not require schema validity.

## Hardware and runtime

The notebook picks the device automatically (CUDA GPU, Apple MPS, or CPU). As an example of the scale of the experiment: on a laptop GPU with 16 GB of shared memory, training took about 28 min for A and 37 min for B (B's repair prompts are longer), with up to ~12 GB of GPU memory, and generating outputs for one model on the 300 validation rows takes a few minutes. A Colab GPU should be comparable or faster. Per-run training time and memory are recorded in `adapters/<condition>/training_log.json`.

## Results

See `results/` once section 2.5 has been run: `test_summary.csv` (final scores) and `figures/` (PNG and PDF).

## Credits

- Dataset: Salesforce [xLAM function-calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC BY 4.0), from *APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets* (Liu et al., 2024).
- Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
- Method: *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., 2021).
