# `src/` — structure

Every module is a CLI (`python3 -m src.<package>.<module> --help`) run from
the repo root, and every module imports its dependencies absolutely
(`from src.core import common`), so a module's location in this tree is
exactly its import path.

```
src/
├── core/          shared foundations
│   ├── common.py       model + tokenizer loading, the dataset loaders (MATH,
│   │                   GSM8K, SVAMP, MATH-500, GSM-Plus, HARP) and the fitting
│   │                   pools, the standard prompt per model family, activation
│   │                   capture (HeadCatcher), batched greedy generation
│   ├── grading.py      the grading protocol: the per-family deterministic
│   │                   graders, the LLM answer restatement, and the OR that
│   │                   yields the final label.
│   │                   `python3 -m src.core.grading --collection <dir>`
│   └── io.py           the on-disk contract: collection layout, naming rules,
│                       row / activation loaders, atomic writers
│
├── steering/      the method
│   ├── elicitation_target.py  the first-token target: the distribution the
│   │                          model's correct answers open with, minus the one
│   │                          its incorrect answers open with
│   ├── head_ranker.py         the correctness direction of every head, and the
│   │                          attribution score (Eq. 9) heads are ranked by;
│   │                          writes heads.sh, directions.npz, elicit_scores.npz
│   ├── operating_point.py     three CPU modes around the GPU scan: `plan`
│   │                          (layer bands from the score profile, alphas
│   │                          matched on dose), `report` (the scan table),
│   │                          `pick` (the operating point)
│   ├── steering_driver.py     the intervention (Eq. 5): the hooks, the cosine
│   │                          dose schedule, resumable generation and scoring
│   ├── vectors.py             the vector file: theta and sigma per head.
│   │                          `export` writes one from a fit, `compare` checks
│   │                          two; the driver steers from one with --vectors
│   └── resume.py              input-stamped skip for the deterministic CPU steps
│
└── utils/
    ├── collect/
    │   ├── collection.py        the collector: run the standard prompt over a
    │   │                        split, label each row, save per-head activations
    │   └── download_dataset.py  fetch a dataset into $DATASETS_ROOT
    └── diagnostics/
        ├── check_collection.py  accuracy and token-cap table of a collection,
        │                        or the live table of a steering run
        ├── first_token_delta.py the first-token contrast on a smoke collection
        └── test_grading.py      the grader's regression suite
```

## How the stages map to modules

| `run_compass.sh` stage | Module | Device |
|---|---|---|
| `collect`, baseline in `best` / `transfer` | `utils.collect.collection` | GPU |
| `format`, grading in `best` / `transfer` | `core.grading` | GPU for the restatement |
| `target` | `steering.elicitation_target` | GPU, under a minute |
| `elicit` | `steering.head_ranker` | CPU |
| `plan`, `report`, `pick` | `steering.operating_point` | CPU |
| `scan`, `best`, `transfer` | `steering.steering_driver` | GPU |
| `vectors` | `steering.vectors` | CPU |

`reproduce.sh` uses `steering.steering_driver --vectors` and `core.grading`
only.

## The on-disk contract

A *collection* is one directory written by the collector:

```
ground_truth.csv    one row per problem: subject, idx, gold and predicted answer,
                    correct, truncated, problem
records.jsonl       per problem: prompt, generation, labels, gold aliases
hidden/, head/      per-problem activations at the last prompt token
args.json           the run configuration
```

`generations/<model>/<dataset>/` in this repository is such a collection
without the activation folders. A *steering run* is a directory holding one
resumable `gen_<config>.jsonl` and one `summary_<config>.json` per (heads, α),
where `<config>` is `H<heads tag>_alpha<α>_com_cos`.
