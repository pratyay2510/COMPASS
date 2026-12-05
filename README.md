<p align="center">
  <img src="assets/banner.svg" alt="COMPASS: Correctness-Mapped Per-head Attribution for Steering" width="100%">
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.7" src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Models" src="https://img.shields.io/badge/models-Llama--3.1--8B%20%7C%20Qwen3--4B%20%7C%20Gemma--4--12B-14324a">
  <img alt="Benchmarks" src="https://img.shields.io/badge/benchmarks-GSM8K%20%7C%20SVAMP%20%7C%20MATH--500%20%7C%20GSM--Plus%20%7C%20HARP-e2543a">
</p>

# COMPASS: Finding Where Reasoning Lives in Language Models

**CO**rrectness-**M**apped **P**er-head **A**ttribution for **S**teering. An
inference-time steering method that elicits reasoning from a frozen LLM using
nothing but the correctness of its own direct answers.

> Explicitly eliciting reasoning substantially improves LLM performance.
> Existing approaches require a predefined characterization of reasoning,
> whether through CoT prompt design, contrastive CoT directions, or via SAE
> derived reasoning features. For mathematical reasoning with verifiable
> answers, we show that a much simpler signal suffices, which is the
> correctness of the model's own direct answer attempts. This signal yields a
> latent direction that elicits reasoning. This direction is decodable within
> the activations of most attention heads, but only a small subset of them can
> be effectively intervened. We introduce COMPASS, an inference-time steering
> method that identifies these heads using a logit-space attribution score and
> steers their activations along the correctness direction, requiring only
> per-head activation statistics. Across three model families and multiple
> math benchmarks, COMPASS outperforms the activation-steering baselines we
> compare against, improves GSM8K accuracy by 16 percentage points on average,
> and approaches CoT accuracy with 20-70% fewer generated tokens. Interventions
> transfer without re-fitting to unseen benchmarks, and ablations show that
> both the correctness direction and the small set of heads carrying it are
> necessary, with the effect concentrated in remarkably few heads.

## 📦 What is in this repository

Everything needed to reproduce the standard-prompt and COMPASS rows of the
paper, for every model and dataset:

| | Path | What it is |
|---|---|---|
| 📝 | [`generations/<model>/<dataset>/`](generations/) | The **standard-prompt run** on the full test split: prompt, generation and label for every problem. |
| 🧭 | [`vectors/<model>/<dataset>.npz`](vectors/) | The **COMPASS steering vectors**: the correctness direction θ and its scale σ for every attention head. |
| 🎯 | [`vectors/settings.json`](vectors/settings.json) | The **operating point** of every result: which heads, which α, which token cap. |
| 🧪 | [`data/<dataset>_<family>calib.json`](data/) | The **fitting pools**: the rows each set of vectors was fitted on, for re-running COMPASS yourself. |
| ⚙️ | [`run_compass.sh`](run_compass.sh) · [`reproduce.sh`](reproduce.sh) · [`download.sh`](download.sh) · [`src/`](src/) | The code: the full pipeline, one-command reproduction from the released vectors, and the dataset/model downloader. |

Models and datasets are not in the repository; [`download.sh`](download.sh)
fetches them.

## 🧠 How it works

```mermaid
flowchart LR
    A["<b>Fit</b><br/>standard prompt on a pool<br/>→ per-head direction θ, scale σ"] --> B["<b>Rank</b><br/>logit-space attribution score<br/>→ top K = 8 heads in a late band"]
    B --> C["<b>Scan</b><br/>band and strength α<br/>on held-out dev rows"]
    C --> D["<b>Steer</b><br/>add α·σ·θ at the selected heads<br/>at every decode step"]
```

1. **Fit.** Run the standard (direct-answer) prompt once over a fitting pool,
   grade each answer, and cache every attention head's activation at the last
   prompt token. Per head, the correctness direction is the unit vector from
   the mean incorrect activation to the mean correct one (Eq. 3), scaled by
   the pool's standard deviation along it (Eq. 4).
2. **Rank.** Score each head by how far its projected direction moves the
   first-token logits toward the tokens that precede correct answers (Eq. 9).
   Only a late band of layers carries mass; the top K=8 heads in that band are
   steered.
3. **Scan.** Choose the layer band and the strength α on held-out dev rows,
   comparing bands at matched dose.
4. **Steer.** Add α σ θ to the selected heads at every decode step (Eq. 5) and
   generate once over the full test split.

## 📊 Results

Accuracy (%) with mean generated tokens in parentheses, as reported in the
paper.

| | Llama-3.1-8B | | | Qwen3-4B | | | Gemma-4-12B | | |
|---|---|---|---|---|---|---|---|---|---|
| | GSM8K | SVAMP | MATH-500 | GSM8K | SVAMP | MATH-500 | GSM8K | SVAMP | MATH-500 |
| Standard prompt | 66.8 <sub>(93)</sub> | 81.0 <sub>(48)</sub> | 42.4 <sub>(345)</sub> | 76.2 <sub>(68)</sub> | 81.0 <sub>(22)</sub> | 55.2 <sub>(250)</sub> | 49.4 <sub>(67)</sub> | 74.7 <sub>(3)</sub> | 68.4 <sub>(347)</sub> |
| **COMPASS** | **83.7** <sub>(143)</sub> | **85.7** <sub>(81)</sub> | **45.2** <sub>(515)</sub> | **89.8** <sub>(138)</sub> | **90.7** <sub>(68)</sub> | **77.8** <sub>(404)</sub> | **88.0** <sub>(140)</sub> | **79.3** <sub>(51)</sub> | **79.8** <sub>(366)</sub> |

Transfer without re-fitting: the GSM8K vectors on GSM-Plus, the MATH vectors
on HARP.

| | Llama-3.1-8B | | Qwen3-4B | |
|---|---|---|---|---|
| | GSM-Plus | HARP | GSM-Plus | HARP |
| Standard prompt | 60.4 <sub>(136)</sub> | 21.5 <sub>(366)</sub> | 65.6 <sub>(82)</sub> | 35.4 <sub>(396)</sub> |
| **COMPASS** | **71.1** <sub>(180)</sub> | **22.7** <sub>(750)</sub> | **80.4** <sub>(164)</sub> | **49.1** <sub>(575)</sub> |

[`vectors/settings.json`](vectors/settings.json) lists, next to the paper's
number for each setting, the `reference` number the released code and
artifacts produce; `./reproduce.sh list` prints both.

## 🚀 Setup

**1. Environments.** One per model family; the three `transformers`
generations do not coexist.

```bash
python3 -m venv .venv-llama  && . .venv-llama/bin/activate  && pip install -r requirements.txt         # Llama-3.1-8B
python3 -m venv .venv-qwen3  && . .venv-qwen3/bin/activate  && pip install -r requirements-qwen3.txt   # Qwen3-4B
python3 -m venv .venv-gemma4 && . .venv-gemma4/bin/activate && pip install -r requirements-gemma4.txt  # Gemma-4-12B (see its header for torch)
```

**2. Paths.** Every machine path lives in [`data/paths.py`](data/paths.py):
where outputs are written, where datasets and model weights are cached, and
the three environments. Fill in section 1 (or put the same assignments in a
git-ignored `data/paths_local.py`), then check it.

```bash
python3 data/paths.py --check
```

**3. Datasets and models.**

```bash
./download.sh datasets     # MATH, GSM8K, SVAMP, MATH-500, GSM-Plus, HARP  -> DATASETS_ROOT
./download.sh models       # Llama-3.1-8B-Instruct, Qwen3-4B, Gemma-4-12B  -> MODEL_CACHE_ROOT
```

`./download.sh dataset gsm8k` or `./download.sh model qwen3_4b` fetches one.
Llama and Gemma are gated on the Hugging Face Hub: accept their licenses and
log in first.

## 🧭 Reproduce a result from the released vectors

Nothing is fitted. The stored standard-prompt prompts are replayed with the
released vectors added at the released heads, and the steered answers are
graded with the same instrument as the standard-prompt rows. Activate the
model family's environment, then:

```bash
./reproduce.sh list              # every released setting
./reproduce.sh llama gsm8k       # one of them: <model> <dataset>
```

`<model>` is `llama`, `qwen3_4b` or `gemma4_12b`; `<dataset>` is `gsm8k`,
`svamp`, `math500`, `gsm_plus` or `harp`. Outputs land in
`$EMBED_ROOT/reproduce/<model>_<dataset>/`, the run resumes per row, and it
ends with your accuracy beside the reference and the paper's.

The operating points, as stored in [`vectors/settings.json`](vectors/settings.json):

| Model | Evaluated on | Vectors fitted on | Band | α | Token cap |
|---|---|---|---|---|---|
| Llama-3.1-8B | GSM8K | GSM8K | 31-31 | 16.88 | 512 |
| | SVAMP | SVAMP | 31-31 | 24.06 | 512 |
| | MATH-500 | MATH | 30-31 | 14.56 | 2048 |
| | GSM-Plus | GSM8K | 31-31 | 16.88 | 2048 |
| | HARP | MATH | 30-31 | 14.56 | 2048 |
| Qwen3-4B | GSM8K | GSM8K | 32-35 | 11.05 | 512 |
| | SVAMP | SVAMP | 35-35 | 45.25 | 512 |
| | MATH-500 | MATH | 35-35 | 20.44 | 2048 |
| | GSM-Plus | GSM8K | 32-35 | 11.05 | 2048 |
| | HARP | MATH | 35-35 | 20.44 | 2048 |
| Gemma-4-12B | GSM8K | GSM8K | 47-47 | 8 | 1024 |
| | SVAMP | SVAMP | 46-47 | 21 | 1024 |
| | MATH-500 | MATH | 47-47 | 5 | 2048 |

### Use the vectors in your own code

A vector file holds `theta` (layers × heads × head_dim, unit directions) and
`sigma` (layers × heads). Steering is `α · σ · θ` added to the input of
`self_attn.o_proj` in the slice of each selected head:

```python
import json
from src.core import common
from src.steering import steering_driver, vectors

s = json.load(open("vectors/settings.json"))["llama/gsm8k"]
tokenizer, model = common.load_model_and_tokenizer(s["model"], "bf16")

heads = steering_driver.parse_heads(s["heads"])                  # [(31, 26), (31, 24), ...]
steerer = steering_driver.Steerer(model, vectors.layer_vectors(s["vectors"], heads), alpha=s["alpha"])

prompt = common.make_chat_prompt(tokenizer, "Natalia sold clips to 48 of her friends in April, "
                                 "and then she sold half as many clips in May. How many clips "
                                 "did Natalia sell altogether in April and May?", dataset="gsm8k")
text, _ = common.generate_batch(tokenizer, model, [prompt], max_new_tokens=512)[0]
print(text)
steerer.remove()                                                 # back to the unsteered model
```

## 🔁 Re-run COMPASS from the fitting pools

Three commands per (model, dataset). Activate the family's environment, then:

```bash
export MODEL_ID=meta-llama/Llama-3.1-8B-Instruct MODEL_TAG=llama DATASET=gsm8k MAX_NEW_TOKENS=512 STEER_MAX_NEW_TOKENS=512

./run_compass.sh all             # 1. collect the fitting pool -> target -> head ranking -> band/alpha grid
./run_compass.sh automate-scan   # 2. scan the grid on the dev rows -> prints the pick (band, alpha)
./run_compass.sh best            # 3. standard-prompt baseline on test, then steer it at the pick
```

For MATH the evaluation split is MATH-500, so step 3 is a transfer:

```bash
export MODEL_ID=meta-llama/Llama-3.1-8B-Instruct MODEL_TAG=llama DATASET=math MAX_NEW_TOKENS=2048 STEER_MAX_NEW_TOKENS=2048
./run_compass.sh all && ./run_compass.sh automate-scan
TRANSFER_DATASET=math500 ./run_compass.sh transfer
```

`MODEL_ID` is the Hub id, `MODEL_TAG` the directory slug (`llama`,
`qwen3_4b`, `gemma4_12b`), `DATASET` one of `math | gsm8k | svamp`. Every
stage resumes per row, so a killed run is re-run with the same command;
append `--nohup` to detach into `logs/`.

After `all`, compare your fit with the released one:

```bash
./run_compass.sh vectors         # writes this fit's vectors.npz and compares it with vectors/<model>/<dataset>.npz
```

To steer at the paper's operating point instead of the scan's pick, pass it:
`BEST_BAND=31-31 BEST_ALPHA=16.88 ./run_compass.sh best`, or
`TRANSFER_DATASET=math500 TRANSFER_BAND=30-31 TRANSFER_ALPHA=14.56 ./run_compass.sh transfer`.
The GSM-Plus and HARP rows are transfers of the GSM8K and MATH fits:
`DATASET=gsm8k TRANSFER_DATASET=gsm_plus ./run_compass.sh transfer` and
`DATASET=math TRANSFER_DATASET=harp ./run_compass.sh transfer`.

### The fitting pools

One manifest per (dataset, model family), `data/<dataset>_<family>calib.json`,
listing rows of the dataset's train split as `[subject, index]` pairs. The
pipeline picks the right one from `MODEL_ID`.

| | GSM8K | MATH | SVAMP |
|---|---|---|---|
| Llama-3.1-8B (`llamacalib`) | 1,600 rows | 1,600 rows | 382 rows + 208 dev rows |
| Qwen3-4B (`qwencalib`) | 1,600 rows | 1,600 rows | 155 rows + 210 dev rows |
| Gemma-4-12B (`gemmacalib`) | 1,044 rows | 1,516 rows | 399 rows + 301 dev rows |

For GSM8K and MATH the manifest is the pool: exactly its rows are collected
and fitted on, and band and α are scanned on rows outside it (GSM8K: other
train rows; MATH: MATH test minus MATH-500). For SVAMP the 700-row train split
is collected whole and the manifest names the rows the direction is fitted on
(`rows`) and the rows band and α are scanned on (`dev_rows`).

### What each step writes

Under `$EMBED_ROOT/zs_<tag>[_<dataset>]_all/`:

| Step | Writes | Contents |
|---|---|---|
| `all` | `<pool>_standard/` | the fitting pool: generations, labels, per-head activations |
| | `outcome_standard[_fit<pool>]/` | `elicit_target.npz` (the first-token target), `heads.sh` (ranked heads per band), `directions.npz` (θ), `plan.sh` (the grid) |
| `automate-scan` | `scan_standard_outcome[_fit<pool>]/E<band>/` | one `gen_*.jsonl` + `summary_*.json` per (band, α) on the dev rows |
| `best` / `transfer` | `test_standard/`, then `best_…/E<band>/` or `transfer_<dataset>_…/E<band>/` | the standard-prompt baseline, then the steered full split |

`./run_compass.sh report` prints the scan table; `./run_compass.sh pick`
prints the operating point alone. Token caps default to 1,024; the values used
for each result are in the table above.

## ✅ Grading

Every accuracy comes from one instrument ([`src/core/grading.py`](src/core/grading.py)):
a deterministic grader on the raw generation, OR the same grader on an LLM
restatement of the answer as `\boxed{…}`. The restatement is requested only
for rows the deterministic pass marks wrong, so it can promote a row but never
demote one. Accuracy is over all rows of the split; a generation that hits the
token cap is graded on its partial text.

Each `generations/<model>/<dataset>/` folder holds `records.jsonl` (prompt,
generation, labels), `ground_truth.csv` (the same labels as a table),
`llm_formatted_answers.jsonl` (the restatements, where they were produced)
and `grade.json` (single-pass accuracy, rows restated, final accuracy).

## 🗂️ Layout

```
COMPASS/
├── run_compass.sh      the pipeline: all -> automate-scan -> best | transfer (+ smoke, report, pick, vectors)
├── reproduce.sh        one result from the released vectors, nothing fitted
├── download.sh         datasets and models
├── data/               paths.py (every machine path) + the fitting-pool manifests
├── vectors/            the steering vectors per (model, dataset) + settings.json (heads, alpha, caps)
├── generations/        the standard-prompt run per (model, dataset)
├── requirements*.txt   one environment per model family
└── src/
    ├── core/           model + dataset loading, the standard prompts, the on-disk contract, grading
    ├── steering/       elicitation_target (first-token target), head_ranker (Eq. 9), steering_driver (Eq. 5),
    │                   operating_point (band/alpha), vectors (the vector file)
    └── utils/          collect (the collector, dataset download), diagnostics
```

More detail on the code: [`src/README.md`](src/README.md).

## 📚 Citation

```bibtex
@inproceedings{dutta2026compass,
  title     = {{COMPASS}: Finding Where Reasoning Lives in Language Models},
  author    = {Dutta, Pratyay and Thopalli, Kowshik and Narayanaswamy, Vivek},
  booktitle = {arxiv},
  year      = {2026}
}
```
