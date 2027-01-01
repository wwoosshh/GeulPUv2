# GeulPU model evaluation guide — make, check and fix GGUF files

<!-- geulpu-doc v1.0.0+dev 2027-01-01 v0.18.0 2026-11-02 f6f03d0b3b97b6c7 -->
<p><sub>Doc version <b>v1.0.0+dev</b> · 2027-01-01 · <a href="versions.md">Version index</a> · First seen v0.18.0 (2026-11-02)</sub></p>

**[한국어](../모델평가안내.md)** · [README](../README.md) · [User guide](user-guide.md) · [Debugger guide](debugger-guide.md) · [Research guide](research-guide.md) · [Plan and measurements (Korean)](../문서/모델평가.md)

**Model evaluation** (**Models › Evaluation** in the sidebar — from 0.23.0; before, the flask button on the left rail) is a test bench for GGUF files. Make a GGUF from a fine-tuned model (a Hugging
Face folder), check that the conversion is right, measure what each quantization changes, count what the fine-tune learned and forgot
against the model before fine-tuning, and remake a file that loses less quality — then compare before and after. With the same files,
data and settings a rerun gives bit-identical results, so a before/after comparison shows only what you changed.

## Contents

- [1. Terms](#1-terms)
- [2. One round — a fine-tuned model to GGUF](#2-one-round--a-fine-tuned-model-to-gguf)
- [3. Data](#3-data)
- [4. Grading rules](#4-grading-rules)
- [5. Reading the metrics](#5-reading-the-metrics)
- [6. Compare with the original model](#6-compare-with-the-original-model)
- [7. Against the model before fine-tuning — learned and forgotten](#7-against-the-model-before-fine-tuning--learned-and-forgotten)
- [8. Improve — restore one matrix group at a time](#8-improve--restore-one-matrix-group-at-a-time)
- [9. Result table · Compare workspaces](#9-result-table--compare-workspaces)
- [10. Files](#10-files)
- [11. From scripts — the API](#11-from-scripts--the-api)
- [12. FAQ](#12-faq)

## 1. Terms

- **Workspace** — the work on one model: a reference model, the GGUF files compared with it (**versions**) and the results. The
  workspace name becomes the name of the files it makes and their model name (`general.name` in the GGUF) — letters and digits in it go
  into the file names as they are.
- **Reference model** — what every version is compared with. A BF16 or F16 file of the same model is best (Q8_0 if it does not fit in
  graphics memory); for a fine-tuned model, the 16-bit file converted with Make GGUF becomes the reference (BF16 when the stored
  weight tensors are bfloat16, F16 when they are float32 or float16). With a file of another model or another fine-tune as the
  reference, every KL measures the wrong thing.
- **Baseline model** (optional) — a GGUF of the model before fine-tuning. When one is chosen, every result on graded data counts what
  the fine-tune learned and forgot (section 7).
- **Version** — a GGUF file to compare (v1, v2, …). Its making settings (type · imatrix · per-matrix types · tool versions) and a note
  are kept with it.
- **Original model** — the Hugging Face folder (`config.json` · `.safetensors` weights · tokenizer files). Conversion, the conversion
  check and Compare with the original model read it.

## 2. One round — a fine-tuned model to GGUF

**To isolate the effect of quantization**, run the reference and candidates in Exact mode. Starting in v1.0.0,
eligible BF16 files default to tensor cores on supported GPUs, which can introduce another difference.
Check each GGUF after conversion. A Q5_K_M label can include Q5_1 matrices in small Gemma 3 files.
See [file compatibility](support.md).

![The Model evaluation page — the workspace list on the left (facts-r16-e6 · facts-r16-e6-replay), and on the right facts-r16-e6's reference model, current state and versions](img/eval/01-workspace-en.png)

The pictures in this guide follow one round with two fine-tunes of Qwen3-0.6B that inject 300 invented facts with LoRA (saved with
transformers 5.22.1).

1. **New workspace** — give it a name, leave the reference model at 'None — convert from the original model with Make GGUF', and set
   the original model folder.
2. **Set up tools** (once) — the button on the Make GGUF card. It shows what it downloads, with sizes and sources, and downloads only
   after you press it:
   - the executables and conversion scripts of a fixed llama.cpp tag (the SHA-256 of every file is checked),
   - two app-only virtual environments made with your Python (3.10 or later) — one with transformers 4.57.6, the version llama.cpp
     pins, and one with transformers 5.22.1 for folders saved with transformers 5 (it shares torch with the first). Python itself is
     not downloaded.
3. **Make GGUF** — source 'Original model folder', conversion type (BF16 · F16 · Q8_0), quantization types (choose several — Q8_0 ·
   Q6_K · Q5_K_M · Q4_K_M · Q4_0 · IQ4_XS). The converted file becomes the reference model and the quantized files become versions. The
   app picks the environment from the `transformers_version` in the folder's `config.json`. The conversion type defaults to the type the
   original weights were saved in — BF16 for bfloat16, F16 for float32 · float16 (the same choice as llama.cpp's `--outtype auto`).
   The type comes from the stored tensors, not from `config.json`: the type holding the most values among tensors of two or more
   dimensions in the safetensors header (the weights are not read; for a split model, the file whose name comes first in the index),
   and `torch_dtype` · `dtype` in `config.json` only when the header cannot be read or FP8 · integer-packed quantization holds the
   most. So a folder whose weights are float32 but whose `config.json` says bfloat16 (a training loop that saves its float32 master
   weights, or DeepSpeed `zero_to_fp32.py` weights next to the config from training) also gets F16, and the card gives `config.json`'s
   value too. Converting a model saved in float32 (common for full fine-tuning) to BF16 puts the KL
   against the original in the 10⁻⁴ range from rounding alone; F16 keeps it in the 10⁻⁶ range — the card shows the original weights'
   type and this reason. When a made file is not supported by the engine, the job
   summary names its type and the reason. In small models whose hidden size or FFN width is not a multiple of 256, k-quants turn into
   llama.cpp's fallback types (Q5_0 · Q5_1 · IQ4_NL), which the engine does not take — use Q8_0 · Q4_0 (the card points this out; Q4_0
   makes the token embeddings and output Q4_0 too). You can also use an imatrix (made from a text file, or a
   file you have) and per-matrix types (one per line, like `attn_v=q6_k` — llama-quantize `--tensor-type`). The number of imatrix
   chunks measured (512 tokens each) is kept in the run log and the versions — a short text gives few chunks.

   ![The Make GGUF card — source 'Original model folder', conversion type BF16, quantization types Q8_0 · Q5_K_M · Q4_K_M · IQ4_XS, no imatrix, a note field](img/eval/02-make-en.png)

4. **Conversion check** — runs by itself after making, and again from the Conversion check card. It compares the GGUF with the
   original folder's small files (the weights are not read):
   - chat template — 5 to 7 conversation cases rendered with both templates are byte-identical,
   - EOS · BOS — the GGUF's end token is one of the original model's end tokens, and whether the original tokenizer adds BOS
     (`add_bos_token` in `tokenizer_config.json`, otherwise the post_processor in `tokenizer.json` — transformers 5 writes it only
     there) matches the GGUF,
   - special tokens · tokenizer — IDs, text and merges match (a SentencePiece GGUF splits by scores without merges, so only the
     vocabulary is compared),
   - settings — the hyperparameters in `config.json` (layers · hidden · FFN · heads · KV heads · head size · RoPE base · RMS eps · vocab
     size) match the GGUF.

   Problems that metadata can fix — template, EOS, `add_bos_token` — get a new version from 'Create fixed version', which keeps the
   tensors and changes only the keys. Different special tokens, tokenizer or settings need a new conversion.

   ![The GGUF conversion check card — chat template, EOS, BOS, special tokens, tokenizer and settings of the reference model (facts-r16-e6-BF16.gguf) all pass](img/eval/03-check-en.png)

5. **Run evaluation** — choose data (section 3), the versions, the compute mode (exact or fast — fast on CUDA only) and the answer
   length. The reference model's answers and the top 64 at every position (the reference values) are made once and reused for the same
   reference model, data and settings. You can also choose a baseline model (before fine-tuning — section 7). Versions the engine does
   not support cannot be picked; their version cards say why.

   ![The Run evaluation card — versions v1 to v4, data facts600, baseline model Qwen3-0.6B BF16, exact, max answer tokens 64](img/eval/04-run-en.png)

6. **Compare with the original model** — the card under the result (section 6). It shows how faithfully conversion and engine
   reproduce the original model.
7. **Improve** — measure which matrix group of a quantized version improves the KL (and the accuracy, with graded data) most when
   restored to a higher type, and remake the version with the groups you choose (section 8).
8. **Before/after** — choose two results in the list. Results with the same data, settings and reference model are compared, and the
   verdict counts conversations that now match the reference model and ones that newly differ.
9. **Result table** — see the workspace's versions in one table and a size and quality chart, and export them as CSV. Compare
   workspaces lines them up type by type with the workspaces of other fine-tunes (section 9).

## 3. Data

Built-in data — `basic60` (60 conversations written by GeulPU, six categories), `tasks40` (40 graded tasks), `gsm8k` (GSM8K test,
1,319) and `mmlu-pro-500` (500 from MMLU-Pro test, even across categories). Sources and licenses show next to the data picker.

**Your own data (JSONL)** — one conversation per line. Import data copies it into `평가\데이터\` in the data folder.

```json
{"id": "q-001", "category": "facts", "messages": [{"role": "user", "content": "When was the Woulwivceim Orchestra founded?"}], "max_tokens": 16, "answer": "1867", "grader": "number"}
```

| Field | Meaning |
|---|---|
| `messages` | The conversation (required) — OpenAI format, with system messages and several turns if you like |
| `id` · `category` | Name and category — metrics and accuracy are also given per category |
| `tools` | Tool definitions (OpenAI format) |
| `max_tokens` | The answer length for this conversation — it takes precedence over the run setting (the result row reads like 'answers 512 tokens (600 from the data lines)') |
| `thinking` | Turns thinking on or off — the run setting by default |
| `answer` · `grader` | The correct answer and the grading rule (section 4) — accuracy is given when present |

**Text (.txt)** — one text, split into tokens and scored on the second half of every 512-token chunk (the positions llama-perplexity
uses). No answer comparison or grading. Set the number of chunks with 'Chunks' on the Run evaluation card or `chunks` in the API
(default 64 — 1 to 4096), taken from the start. Asking for more chunks than the text has measures what there is, and the result
records the measured number ("201 chunks (requested 4096)" — the same text lines up as the same settings whatever was requested). The
model's maximum position (context) has to be 512 or more (small models with 512 work).

## 4. Grading rules

| grader | Correct when |
|---|---|
| `number` | the **last number** in the answer equals the number in the correct answer (after `####` when the correct answer has one — GSM8K). Numbers are `[-]digits[,digits…][.digits…]` — commas are dropped and leading zeros of the integer part, trailing zeros and the point of the fraction are removed: `1,000` = `1000`, `12.50` = `12.5`, `3.0` = `3`, `-0` = `0` |
| `choice` | the last letter A–J (not followed by a letter) after `answer is` (any case) and a space, `:` or `(`; if there is none, the whole answer is `X`, `(X)`, `X.` or `X)` — equals the correct letter |
| `exact` | after trimming, lowercasing English letters, collapsing runs of whitespace and dropping a final `.` `!` `?` `。`, the texts are equal |
| `tool_call` | the first tool call has the same name and the same arguments — compared as JSON (object keys in any order, numbers by value). The answer looks like `"answer": {"name": "get_weather", "arguments": {"city": "Seoul"}}` |

Conversations with `tools` work only with chat templates whose tool-call format GeulPU reads (Qwen's `<tool_call>` JSON · Llama 3's
JSON · Qwen3.5 · Coder XML · MiniCPM XML · Gemma 4). A model fine-tuned to another format fails the evaluation with the reason (`error`
in the run log `run-*.jsonl`).

The 95 % interval of accuracy is a bootstrap — accuracy over 1,000 resamples of the n conversations, the 25th and 975th values (the
seed is fixed, so a rerun gives the same interval). Whether the reference model and the evaluated model got each conversation right
is shown side by side, with counts of 'reference only' and 'evaluated only'.

## 5. Reading the metrics

![The v3 (Q4_K_M) result — 16 of 600 answers differ, KL 0.0207, top-1 99.36 %, accuracy 97.33 % (reference model 100 %), and against the model before fine-tuning 0.33 %, learned 582, forgotten 0](img/eval/05-result-en.png)

**(a) Distributions on the same tokens** — both models score the reference model's greedy answer token by token. The difference comes
from the weights alone.

- **KL divergence** KL(reference ‖ evaluated) — from the reference model's top 64 tokens and one bucket for the rest. Merging the rest
  makes it a **lower bound** of the full-vocabulary value (about 98 % of it on Qwen3-0.6B). Mean · 99th percentile · maximum.
- **Top-1 agreement** — the share of positions where both models rank the same token first.
- **Δp** — the probability difference of the token the reference model chose (reference − evaluated) · **PPL ratio** — exp of the
  mean negative log-probability difference of that token.
- **PPL · NLL** — the mean negative log-probability (nat) of the same tokens and its exp, for both the reference model and the evaluated
  model. Text data also gives **BPB** (bits per byte of the text) — divided by bytes, so models with different vocabularies can be
  compared (measure such a model as the reference model of its own workspace on the same data). The bytes are exactly the bytes the
  scored tokens stand for (a character cut at a chunk boundary counts with its own bytes — the same as an independent count with the
  tokenizer).

**(b) Each model's own answers** — both models answer the same conversations greedily with their own GGUF chat templates. Template and
EOS faults show up here.

- **Answers that differ** · **first diverging step** — when the reference model's margin (top-1 minus top-2) at that step is below 0.05
  nat, the answers split at a 'small-margin step' (a place where a tiny numeric difference can flip the choice).
- **Finish reasons** — stopped at EOS or cut at the length limit.

**Sense of scale** — measured on this PC (Qwen3-0.6B, exact). KL depends strongly on the data — confident answers to factual questions
give small values, open conversations and long answers large ones. Compare only results with the same data and the same reference
model.

| Type | wikitext-2 · text mode · context 512 — reference Q8_0, evaluated files requantized from it | facts600 · answers 16 — fine-tune with 300 injected facts, reference BF16 |
|---|---|---|
| Q6_K | 0.0099 | — |
| Q5_K_M | 0.0253 | 0.0010 (accuracy 100 %) |
| Q4_K_M | 0.0883 | 0.0207 (97.33 %) |
| IQ4_XS | 0.1133 | 0.0636 (93.33 %) |

The left column scores the same positions as llama.cpp's `llama-perplexity --kl-divergence`; the type order, top-1 and PPL ratio match
llama.cpp. The KL values are lower than its Mean KLD because of top 64 + rest — about 0.88 times at Q4 types, and 0.6–0.7 times at
Q8_0, where the KL is small.

## 6. Compare with the original model

Feeds the result's reference values (the reference model's answers and the top 64 at every position) to the original model
(transformers, CPU) token by token and compares every position. It uses a Make GGUF virtual environment — the one matching the major
transformers version that saved the original folder (4.57.6 or 5.22.1). Compute type float32 (default — bfloat16 weights are widened
exactly) or bfloat16. Only results on chat data are compared (not text data yet — the card does not appear).

![The Compare with the original model card — KL 1.1e-6, top-1 100 %, 2,500 positions, 600 conversations; the 9 hyperparameters are the same in config.json, transformers and the GGUF](img/eval/06-original-en.png)

- **Settings** come first — the 9 hyperparameters as stored in the GGUF, in `config.json` and as read by transformers. When transformers
  read them differently from `config.json`, the model it would run is not the saved model, so it stops without a KL and says what
  differed. When only the GGUF differs, it compares and flags it — that difference shows in the KL.
- **Scale** — with a 16-bit reference model a correct conversion gives a KL far below 10⁻³ (measured on this PC: 3.5 × 10⁻⁶ to
  1.0 × 10⁻⁴ — smaller when the answers are more certain). Above 10⁻³ the screen flags it. With a Q8_0 reference model it is around
  1.6 × 10⁻³, and the versions' KL is measured on top of that. When the original model was saved in float32 · float16 (the type of
  the stored tensors — section 2, step 3) and the reference model is BF16, rounding alone can put it in the 10⁻⁴ range (the
  conversion is not wrong — the screen says so, and gives `config.json`'s value when it says otherwise); for a reference closer to
  the original values, make it with conversion type F16 (10⁻⁶ range).
- **Time** — the original model runs once per conversation on the CPU, so the time grows with the number of conversations and the
  answer length (60 short answers take under a minute; the 1,319 of GSM8K took 24 minutes on this PC). While it runs, the job step
  shows "conversation k/n · about … left", and **Conversations to compare** (the first n — 0 means all) shortens it. The app takes no
  other job meanwhile.
- **Comparing again** — each number of conversations and compute type keeps its own result. The card shows the one that compared the
  most and lists the others as "Other comparison" lines — a quick re-check of the first n leaves the full comparison as it was.

## 7. Against the model before fine-tuning — learned and forgotten

KL and accuracy against the reference model (the fine-tuned model's BF16) measure what conversion and quantization lost. What the
fine-tune learned and forgot shows only against the model before fine-tuning.

- On the Run evaluation card, choose the GGUF of the model before fine-tuning under **Baseline model (before fine-tuning — optional)**
  (it has to be in the app's model list). The workspace keeps it for later evaluations. Learned and forgotten are counted on graded
  data (data with `answer`). With text data, the result's **PPL** cells show that model's PPL on the same tokens and the PPL ratios
  'reference ÷ baseline · evaluated ÷ baseline' — how far continued pretraining lowered the PPL shows here.
- The baseline model's answers are made once, like the reference values, and reused for the same model, data and settings (the run log
  says when the saved answers are used).
- **Against the model before fine-tuning** on the result screen (the lower part of the picture in section 5) — the baseline model's accuracy (95 % interval) and, for the reference
  model and the evaluated model each, the accuracy difference from it (%p) and the number of conversations **learned** (the model
  before fine-tuning got it wrong, this model right) and **forgotten** (the model before fine-tuning got it right, this model wrong).
  The result table (section 9) gets a 'Before fine-tuning' row.
- Data that asks only about the injected knowledge cannot show forgetting — the model before fine-tuning did not know it, so there is
  nothing to forget. Evaluate on general-ability data (`gsm8k` · `mmlu-pro-500`) too.

Example — measured on this PC (Qwen3-0.6B fine-tuned on 300 invented facts with short answers): on facts600 the model before
fine-tuning scores 0.33 %, and the fine-tuned BF16 learned 598 and forgot 0. On GSM8K the model before fine-tuning scores 60.35 % and
the fine-tuned BF16 5.08 % (learned 22 · forgotten 751) — it learned only short answers and forgot how to work problems out. A second
fine-tune with 259 of the base model's own answers mixed in came back to 60.20 %.

## 8. Improve — restore one matrix group at a time

Start from a version quantized with Make GGUF (the base version). For each group, a trial file restores only that group to the restore
type (Q6_K · Q5_K · BF16), with the base version's type and imatrix, and is evaluated on the same data to see how much the KL drops.
Chat and text data both work — measured on text from the model's field, it shows the groups that cut the loss in that field.

![The Improve card — base version v3 (Q4_K_M), facts600, restore type Q6_K; per group KL, vs base, size, per MB, accuracy (vs base, %p) and reference only correct; blk 0-8, ffn_down and attn_output preselected; the size and quality table below](img/eval/07-improve-en.png)

- Groups — `attn_q` · `attn_k` · `attn_v` · `attn_output` · `ffn_gate+ffn_up` (the engine reads both with one type) · `ffn_down` ·
  `token_embd` · `output` (when separate), and optionally the three thirds of the layers.
- Table — per group: KL · reduction against the base · added size · reduction per MB. With graded data also **Accuracy (vs base, %p)**
  (the tooltip gives the 95 % interval) and **Reference only correct** (conversations the reference model got right and the trial file
  wrong).
- Preselected — by **Choose by** (KL or accuracy, with graded data): among groups that cut the KL by more than 5 % or that raised the
  accuracy, the three with the largest reduction or gain per MB (layer thirds included — you can change the ticks). With few
  conversations an accuracy difference can be chance. Values measured group by group do not add up — the evaluation after making is the
  real value.
- **Make with the chosen groups** — remakes the version with the chosen groups at the restore type and evaluates it together with the
  base version on the same data. The chosen groups go into the file name and the note (for example
  `facts-r16-e6-Q4_K_M+ffn_gate+ffn_up+attn_v.Q6_K.gguf`). The base version is not measured again when a result with the same file,
  data and settings exists.
- **Size and quality** — at the bottom of the card, this workspace's versions measured with the same data and settings are listed by
  size and quality (by the Choose by setting), and a version is flagged when a smaller one is as good or better — in the picture,
  v5 made with the chosen groups (425 MB · 99.83 %) sits next to v2 Q5_K_M (424 MB · 100 %). When nothing smaller exists, a version at
  most 5 % larger with a KL of 0.7× or less is pointed out too. At the same size a standard type that other runtimes also know can be
  the better choice, so evaluate the standard-type versions on the same data too.

## 9. Result table · Compare workspaces

**Result table** (a card on the workspace screen) — choose one **Data · settings** combination (data · compute mode · answer length ·
thinking · chunks) to put each version's latest result in one table.

- Columns — version (note) · type · size · KL · top-1 · answers that differ · accuracy (graded data — the tooltip gives the 95 %
  interval) · PPL · BPB (text data). Rows for the reference model and the model before fine-tuning (section 7) follow underneath —
  their accuracy with graded data, their PPL · BPB with text data (from the latest result of that data and setting). BPB from text
  results made before 0.20.0 carries a * — bytes were counted the old way (a character cut at a chunk boundary as a 3-byte
  replacement character), so it is 0.06 – 0.09 % lower; evaluating again corrects it.
- **By category** — accuracy (graded data) or KL per category (`category`).
- **Size and quality chart** — size across, **Quality** up (KL on a log scale, or accuracy). Filled points are the frontier — versions
  with no smaller version that is as good or better. An outlined point has a smaller version that is as good or better.
- **Export CSV** — every result of the workspace (version × data · settings), one row each, plus per-category rows. The columns are
  `workspace` · `version` · `label` · `file` · `type` · `size_bytes` · `data` · `mode` · `max_tokens` · `thinking` · `category` ·
  `items` · `kl_mean` · `kl_p99` · `top1` · `ppl_ratio` · `answers_differ` · `answers_compared` · `near_tie` · `accuracy` ·
  `accuracy_lo` · `accuracy_hi` · `ref_accuracy` · `ref_only` · `cand_only` · `finished` · `result_dir` · `chunks` (text — the
  measured number) · `nll_ref` · `nll` · `ppl_ref` · `ppl` · `bpb_ref` · `bpb` · `baseline_ppl` · `baseline_bpb` · `app` (the
  GeulPU version that made the result).

![The Result table — facts600, exact, answers 64 tokens; per version type, size, KL, top-1, answers that differ and accuracy, with rows for the reference model and the model before fine-tuning; below, the size and quality chart (filled v4, v3, v2 and v1 are the frontier, v5 is outlined)](img/eval/08-table-en.png)

**Compare workspaces** (a button above the workspace list once two or more workspaces have results) — lines up workspaces measured
with the same data and settings, type (row) by workspace (column). The first row is each workspace's reference model (type ·
accuracy); each cell gives the KL (against that workspace's reference model) and the accuracy (in brackets, the difference from that
workspace's reference model) — which fine-tune, A or B, loses less at Q4_K_M. Each cell lists every version of its row with the
version and its note (all of them when a type has several versions, such as Q4_K_M made without an imatrix and with two texts), and
versions the app made with an imatrix get a row per imatrix text (for example "Q4_K_M · imatrix ko_imatrix.txt"). With text data
each cell also shows that model's PPL · BPB, the reference-model row shows the reference model's PPL · BPB, and a "Before
fine-tuning" row (accuracy · PPL · BPB) appears when a workspace has a baseline model — which of continued pretraining, merges and
vocabulary extension has the lowest BPB shows in one table (BPB compares across vocabularies). Text results are grouped by the
measured number of chunks, so a setting's name shows only that number, such as "201 chunks" (the requested number can differ per
result — results from 0.19.0 join the same setting). The chosen workspaces' results export as one CSV.
**Paired test** — choose two results among every version with a result for that data and setting (across workspaces too, reference
models included — for example the BF16 of SFT ↔ DPO) to pair them conversation by conversation: only A right · only B right · both
right · both wrong, with a sign-test p.

![Compare workspaces — facts-r16-e6 and facts-r16-e6-replay type by type with KL and accuracy: at Q4_K_M facts-r16-e6 keeps 97.33 % (−2.67 %p) and the replay 92.00 % (−7.50 %p)](img/eval/09-workspaces-en.png)

The example in the picture: the replay fine-tune, which mixed in the base model's own answers (it undid the GSM8K forgetting —
section 7), loses more of the injected facts to quantization — 97.33 % against 92.00 % and KL 0.0207 against 0.0885 at Q4_K_M.

## 10. Files

Under the data folder (`--data` · `--자료`, or the `GEULPU_HOME` environment variable; `%USERPROFILE%\GeulPU` by default):

| Path | Contents |
|---|---|
| `평가\작업공간\<id>\workspace.json` | Name · original folder · reference model · baseline model · versions (making settings · note) |
| `평가\작업공간\<id>\결과\<time>-<version>\` | `summary.json` (metrics · accuracy · against the model before fine-tuning (`baseline`) · reproduction info · result hash) · `items.jsonl` (per conversation — with a baseline model, also whether it got the conversation right, `base_correct`) · `positions.bin` (per position KL · top-1 · Δp …) · `diverge.jsonl` (where answers split) · `run-<version>.jsonl` (run log of the generated answers — 'Open in debugger'; a request the server refused keeps its body in `error`) |
| `평가\기준값\<first 16 of the key>\` | `reference.json` · `topk.bin` (reference values) · `run-ref.jsonl` · `original*.json` (Compare with the original model — the full comparison `original.json`, the first n `original-n<n>.json`, with `-bfloat16` at the end for bfloat16) — the baseline model's answers are kept the same way, in that model's key folder |
| `평가\작업공간\<id>\검증\` · `개선\` | Conversion check and improvement reports |
| `평가\데이터\` | Imported data |
| `made\<workspace>\` | Made GGUFs · imatrix · the conversion check's fixed versions (under the model folder when it is an ASCII path — llama.cpp's tools cannot open non-ASCII paths) |
| `tools\` | llama.cpp executables · conversion scripts · virtual environments · `state.json` |

**Reproduction info** (the folded section of a result · `reproduce` in `summary.json`) — SHA-256 of the reference and evaluated files,
GeulPU version and commit, device, kernel modules and their hashes, data SHA-256, settings and the result hash. With the same files,
data, settings and GeulPU version, a rerun gives the same result hash.

## 11. From scripts — the API

Scripts use the same API as the screen (the app's address, `http://127.0.0.1:44544` by default). Jobs (make · evaluate · compare ·
improve …) run one at a time — a `POST` starts a job, and `job` in `GET /api/state` (`state` · `summary` · `reason`) shows its progress
and end. `POST /api/job/cancel` stops it and `GET /api/job/log?from=<line>` reads its log.

| Request | What it does · body (JSON) |
|---|---|
| `GET /api/eval` | Workspaces, versions and results, and the data list — each result has `settings` (for text, `chunks` is the measured number and `chunks_requested` a larger request) · `metrics` · `accuracy` · `categories` (per category) · `baseline` (against the model before fine-tuning) · `text` (bytes · BPB) · `app` (the GeulPU version that made the result); each workspace has `original_dtype` (the type the original weights were saved in — from the safetensors tensors, or `config.json` when they cannot be read) and, when `config.json` says otherwise, `original_config_dtype` |
| `POST /api/eval/workspace` | `{"action": "create", "name", "reference": "<model id or empty>", "original_dir"}` · `update` (`id` · `name` · `current` · `baseline`: the baseline model's id, empty to remove it) · `delete` (`id`) |
| `POST /api/eval/version` | `{"workspace", "model", "label"}` — adds a GGUF from the app's model list as a version (`action: "delete"` with `id` removes one) |
| `POST /api/eval/data/import` | `{"path", "name"}` — imports JSONL or TXT |
| `POST /api/eval/tools` | Set up tools — `{"python": "<path, empty for automatic>"}` · `GET` shows what it downloads and the installed tools |
| `POST /api/eval/make` | `{"workspace", "from": "convert" or "ref", "source_dir", "outtype": "bf16" · "f16" · "q8_0", "quants": ["Q4_K_M"], "imatrix": {"mode": "none" · "text" · "file", "path"}, "tensor_types": ["attn_v=q6_k"], "label"}` — leaving out `outtype` follows the original weights (bfloat16 → bf16, float32 · float16 → f16) |
| `POST /api/eval/check` · `GET /api/eval/check?workspace=&version=` | Conversion check `{"workspace", "version": "ref" or "v1", "original_dir"}` · the last report |
| `POST /api/eval/fix` | A new version with fixed metadata `{"workspace", "from", "changes": [{"key", "type", "value"}]}` |
| `POST /api/eval/run` | Evaluate `{"workspace", "versions": ["v1"], "data", "mode": "exact" · "fast", "max_tokens", "thinking", "slots", "chunks"}` — `chunks` is the number of text-data chunks (default 64). 400 with the reason when the engine does not support the reference model or a version |
| `GET /api/eval/result?workspace=&dir=` · `/api/eval/item?workspace=&dir=&i=` · `/api/eval/compare?workspace=&a=&b=` | A result · one conversation · before/after |
| `POST /api/eval/original` · `GET /api/eval/original?workspace=&dir=` | Compare with the original model `{"workspace", "dir", "original_dir", "dtype": "float32", "limit": 0}` — `limit` is the first n conversations (0 for all), chat-data results only · the values of the comparison that compared the most (`conversations` · `conversations_total` · `original_dtype`, and `original_config_dtype` when `config.json` says otherwise) with `file`, and `runs`, a summary of every stored comparison |
| `POST /api/eval/improve` · `GET /api/eval/improve?workspace=` | Improvement measurement `{"workspace", "base", "data", "max_tokens", "restore": "q6_k", "layer_ranges": true}` · the last report — every row has `kl_mean` · `size` · `size_diff` · `kl_cut` (the share of the base version's KL removed) · `kl_cut_pct_per_mib`, and with graded data `accuracy` · `accuracy_diff` · `accuracy_pp_per_mib` |
| `POST /api/eval/debug` · `/api/eval/open` | Send a result's run logs to the debugger · open the result folder |

Example — evaluate version v1 on facts600 and read the accuracy (Python standard library only):

```python
import json, time, urllib.request

U = "http://127.0.0.1:44544"
def post(path, body):
    q = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(q).read())
def get(path):
    return json.loads(urllib.request.urlopen(U + path).read())

ws = [w for w in get("/api/eval")["workspaces"] if w["name"] == "facts r16-e6"][0]
post("/api/eval/run", {"workspace": ws["id"], "versions": ["v1"], "data": "facts600", "mode": "exact", "max_tokens": 512})
while (get("/api/state").get("job") or {}).get("state") == "running":
    time.sleep(2)
r = get("/api/eval")["workspaces"]
r = [w for w in r if w["id"] == ws["id"]][0]["results"][-1]
print(r["dir"], r["metrics"]["kl_mean"], (r.get("accuracy") or {}).get("cand"))   # accuracy — "ref" for the reference model
```

To run a separate app, use `GeulPU --port 44600 --data D:\eval-data --no-open` (Korean names `--포트` · `--자료` · `--열지않음`).
`GeulPU --help` lists every option.

## 12. FAQ

- **How do I see whether the fine-tune forgot what the model could do before?** — on the Run evaluation card, choose the model before
  fine-tuning as the baseline model and evaluate on general-ability data such as `gsm8k` · `mmlu-pro-500`. 'Forgotten' in the result
  counts conversations the model before fine-tuning got right and this model got wrong (section 7).
- **My model was trained and saved with transformers 5 and does not convert** — press Set up tools again. It adds the transformers 5
  environment (about 30 MB). llama.cpp pins transformers 4.57.6, and 4.x cannot read the `tokenizer_config.json` that 5.x writes.
- **The KL is not 0 — is the conversion wrong?** — between a 16-bit reference model and the original model, the KL is 10⁻⁶ to 10⁻⁴ from
  differences in computation order and precision. Above 10⁻³, look at the conversion check's Settings item and the original folder.
- **A small model's version says the engine does not support it** — read the reason on the version card. When the hidden size or FFN
  width is not a multiple of 256, k-quants (Q6_K · Q5_K_M · Q4_K_M · IQ4_XS) turn into llama.cpp's fallback types, which the engine
  does not take — make Q8_0 · Q4_0 instead. Models with an odd head count (SmolLM2-360M and the like), architectures outside the support
  table, and files whose config carries RoPE scaling (YaRN and the like) are not supported in any type (unlike the YaRN that GeulPU
  turns on as a setting).
- **Does a rerun give the same result?** — with the same files, data, settings and GeulPU version, down to the result hash. That is why
  a before/after comparison is judged from one run.
- **The debugger asks me to score the run** — the probabilities that the evaluation measured are the reference model's answers scored by
  both models. The debugger's breakpoints come from each model's scores on its own answers, so they are made separately with that
  model loaded.
