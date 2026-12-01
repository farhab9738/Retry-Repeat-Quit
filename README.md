# Replication package

**Paper:** *Retry, Repeat or Quit: What Small Local Agents Do After a Tool Call Fails*

This package contains the exact code that produced every result in the paper, all raw model outputs,
the analysis outputs, and a script that checks that the results are unchanged and reproduces every
reported number from the raw logs. Author information has been removed for anonymous review.

## 1. Verify the results in 5 minutes (no GPU, no models, no network)

```bash
python -m pip install -r requirements.txt
python scripts/08_verify_package.py
```

The script does two things and ends with `VERIFIED`:

1. **Integrity.** It recomputes the SHA-256 hash of every file listed in `SHA256SUMS` and reports any file
   that is missing or changed. It also prints the SHA-256 of `SHA256SUMS` itself, which is printed in the
   paper. If the two match, no result file has changed since the paper was written.
2. **Reproduction.** It re-runs the complete analysis from the raw episode logs in a temporary folder and
   compares every number in the 17 frozen summary files with the recomputed ones. All statistics use fixed
   seeds, so they match exactly.

On Linux or macOS the integrity check can also be done without Python: `sha256sum -c SHA256SUMS`.

To regenerate the figures of the paper from the raw results:

```bash
python scripts/03_analyze.py --only backfire backfire_sampling backfire_ext   # tables, Fig. 1
python scripts/07_paper_figures.py --out figures_regenerated                  # Figs. 2, 3, 4
```

## 2. Where each result of the paper comes from

| Paper item | File |
|---|---|
| Tables I and II (task variants, conditions) | `src/tcr/multistep.py` (`VARIANTS`, `CONDITIONS`), `configs/backfire.yaml` |
| Table III (per-model results) | `results/backfire/summary/backfire_per_model.csv` |
| Table IV (conditions pooled) | `results/backfire/summary/backfire_summary.json` (`per_condition`) |
| Fig. 1 (repeat rate vs model size) | `results/backfire/summary/fig_backfire_scale.pdf` |
| Fig. 2 (next action after the first failure) | `scripts/07_paper_figures.py` from `backfire_first_failure_events.csv` |
| Fig. 3 and the probability replay numbers | `results/backfire/logprob_gain.jsonl`, `results/backfire/summary/backfire_logprob_*` |
| Fig. 4 and the reasoning / native tool results | `results/backfire_ext/summary/backfire_ext_thinking.csv`, `backfire_ext_native.csv` |
| Robustness to sampling | `results/backfire_sampling/summary/` |
| Model sizes and quantization | `results/model_info.json` (reported by Ollama at run time) |
| Paper figures as used | `figures/` |

## 3. Contents

| Path | What it is |
|---|---|
| `src/tcr/` | the harness: task generator and mock tools (`multistep.py`), Ollama client (`backends.py`), JSON parsing, analysis and statistics, probability replay (`logprob.py`) |
| `scripts/` | `00` check setup, `01` prepare, `02` run, `03` analyze, `05` merge runs, `06` probability replay, `07` paper figures, `08` verify this package |
| `configs/` | the exact configurations used: `pilot.yaml`, `backfire.yaml` (main study), `backfire_sampling.yaml` (temperature 0.7), `backfire_ext.yaml` (reasoning and native tools) |
| `results/pilot/` | pilot run (2 models, 24 tasks, 4 conditions; 192 episodes) |
| `results/backfire/` | main study (15 models x 6 conditions x 96 tasks; 8,640 episodes) and the probability replay |
| `results/backfire_sampling/` | robustness run (4 models x 4 conditions x 48 tasks x 3 samples; 2,304 episodes) |
| `results/backfire_ext/` | reasoning on (Qwen3) and native tool interface (912 episodes) |
| `results/*/summary/` | analysis outputs exactly as used for the paper |
| `tests/` | 37 automated tests with scripted agents (`python -m pytest -q`) |
| `data/bfcl/` | Berkeley Function Calling Leaderboard data, used only by the optional single-turn code path and the tests |
| `figures/` | the four figure files used in the paper |
| `SHA256SUMS` | SHA-256 of every file in the package except this README |

### Raw data format

`results/*/multistep.jsonl` has one JSON object per episode. Main fields: `model` (Ollama tag), `model_label`,
`params_b`, `strategy` (harness condition), `id`, `family`, `variant`, `sample`, `outcome`, `success`,
`looped`, `failure_events` (each failure with its `kind` and the model's `next_action`), `trace` (every model
output, step by step), token counts, latency, and `transport_error` (set for the 47 episodes that Ollama
aborted with "token repeat limit reached"; they are excluded from the analysis). Verbatim episodes with a
failure also carry `probe`: the exact conversation before the first failed call, used by the replay.

`results/backfire/logprob_gain.jsonl` has one row per re-scored conversation with the log-probabilities of
the failed call before and after each failure record and the corrective gain `G_*`.

## 4. Re-running the experiments

Requirements: Python 3.10 or newer, [Ollama](https://ollama.com), and an NVIDIA GPU with 8 GB or more for the
7 to 8B models.

```bash
python -m pip install -r requirements.txt
python -m pytest -q                                                   # 37 passed
python scripts/00_check_setup.py --config configs/backfire.yaml --pull
python scripts/02_run.py --config configs/backfire.yaml               # main study
python scripts/02_run.py --config configs/backfire_sampling.yaml      # robustness run
python scripts/02_run.py --config configs/backfire_ext.yaml           # reasoning and native tools
python scripts/03_analyze.py
```

Probability replay (needs the GPU build of PyTorch, and accepted licences for gated models):

```bash
python -m pip install -r requirements-replay.txt
python scripts/06_logprob_replay.py --selftest HuggingFaceTB/SmolLM2-360M-Instruct
python scripts/06_logprob_replay.py --config configs/backfire.yaml --models SmolLM2-360M Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-3B
python scripts/06_logprob_replay.py --config configs/backfire.yaml --models Qwen2.5-7B Qwen3-8B --load-8bit
```

Runs resume after interruption and can be split across machines (`--models`, then `scripts/05_merge.py`).

### Environment used for the paper

| Component | Version |
|---|---|
| Ollama | 0.40.18 (default quantization of each tag, see `results/model_info.json`) |
| Python | 3.13 |
| transformers / bitsandbytes | 5.24.1 / 0.50.2 (probability replay only) |
| Operating system | Windows |
| GPU | <GPU model and memory> |

Greedy decoding (temperature 0) with seed 42 and an 8k-token context were used everywhere except the
sampling run (temperature 0.7, three samples). Note that Ollama tags can be updated by their publishers:
for example, the plain `qwen3:4b` tag now points to a reasoning-only release, which is why the configs use
`qwen3:4b-q4_K_M`. A re-run with updated model files may therefore differ slightly from the frozen results;
the verification in Section 1 always refers to the frozen outputs.

## 5. Licences

- Code: MIT (`LICENSE`).
- Results and model outputs in `results/`: CC BY 4.0 (`LICENSE-DATA`). Model outputs were generated with
  models whose own licences and use policies continue to apply (Llama 3 Community License, Gemma Terms of Use,
  Apache-2.0 for Qwen and SmolLM2).
- `data/bfcl/`: Apache-2.0 (`data/bfcl/LICENSE-BFCL-Apache-2.0`), from the Berkeley Function Calling Leaderboard.
