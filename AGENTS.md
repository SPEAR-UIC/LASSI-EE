# AGENTS.md

Background and orientation for AI coding assistants working in this repository. This
file documents how the project is put together today; it intentionally does not cover
roadmap items or work in progress.

## Related projects

LASSI-EE is part of a small family of research tools exploring LLM-based automated
refactoring of parallel scientific GPU/HPC code, from the same research group
(SPEAR-UIC, in collaboration with Argonne National Laboratory). Understanding where this
repository sits in that family helps when a user asks "how does this relate to LASSI" or
wants help citing the work:

- **LASSI** — the original self-correcting pipeline for translating parallel scientific
  code between languages (e.g., CUDA to OpenMP) via an iterative LLM self-correction
  loop. LASSI-EE's self-correction loop and prompt-driven refactoring approach build
  directly on this design.
  > Dearing, M. T., Tao, Y., Wu, X., Lan, Z., Taylor, V. "LASSI: An LLM-based Automated
  > Self-Correcting Pipeline for Translating Parallel Scientific Codes," International
  > Workshop on Large Language Models and HPC (LLMxHPC), IEEE International Conference
  > on Cluster Computing (CLUSTER) (2024). DOI: 10.1109/CLUSTERWorkshops61563.2024.00029
- **LASSI-EE** (this repository) — re-targets the same self-correction loop at
  energy-efficiency refactoring, using runtime GPU power profiling and an LLM-as-judge
  screening step.
  > Dearing, M. T., Tao, Y., Wu, X., Lan, Z., Taylor, V. "LASSI-EE: LLM-based automated
  > refactoring of parallel scientific codes for energy efficiency," Proceedings of the 3rd
  > International Workshop on Energy Efficiency with Sustainable Performance (EESP '26),
  > held with SC26: The International Conference for High Performance Computing,
  > Networking, Storage and Analysis (Nov. 2026). DOI: 10.1109/SCW72768.2026.00196
- **LASSI-Verify** — replaces human review / LLM-judge screening with a three-tier
  empirical verification framework (invariant assertions, observational equivalence,
  metamorphic testing) plus a witness chain for cheat-resistant loop-deletion detection.
  > M. T. Dearing, X. Wu, Z. Lan, and V. Taylor, "LASSI-Verify: Adaptive empirical
  > verification of LLM-generated parallel scientific code transformations," Proceedings
  > of the 10th International Workshop on Software Correctness for HPC Applications
  > (Correctness '26), held with SC26: The International Conference for High Performance
  > Computing, Networking, Storage and Analysis (Nov. 2026). DOI: 10.1109/SCW72768.2026.00051

See [`CITATION.cff`](CITATION.cff) for the machine-readable citation of this repository.

## Project overview

LASSI-EE refactors parallel scientific CUDA/HIP GPU codes for energy efficiency. For
each application it profiles the source code on the target GPU, asks an LLM for a
zero-shot "vanilla" refactoring as a baseline, then runs a self-prompted loop: the LLM
writes a refactoring plan and a candidate, compiler/runtime errors are fed back until
the candidate runs (self-correction), the candidate is power-profiled and screened by an
LLM-as-a-Judge, and the lowest-energy passing version is kept. Results are reported per
trial; the paper uses 30 independent trials per application and GPU.

## Repository layout

```
LASSI_power_pipeline_v3.ipynb  Entry point: configure experimental_setup(), run the cells
source_apps.json        Benchmark registry (app folder, execution params, lines of code)
requirements.txt        Python dependencies (includes JupyterLab)
CITATION.cff            Machine-readable citation for this repository

lassi/                  Core package
  pipeline_v3.py          Pipeline orchestration (Stages 1-4 for one trial)
  pipeline_methods.py     Stage 0 source testing, code analysis, refactor-plan generation
  llm_config.py           LLM backend configs (openai_compatible, ollama, legacy argo)
  llm_methods.py          LLM call wrappers for each pipeline role (coder, judge, etc.)
  code_manager.py         Compile/execute via subprocess (nvcc, hipcc, or make for miniApps)
  prompt_dictionary.py    All LLM prompt templates
  gpu_detector.py         NVIDIA/AMD GPU vendor and CUDA architecture detection
  get_power.py            NVIDIA power monitoring (via the nvidia-ml-py package)
  amd_power.py            AMD power monitoring (rocm-smi)
  context/                Background-knowledge documents (CUDA/HIP guides, few-shot examples)

source_codes/HeCBench/   The 20 HeCBench kernels in the reported experiment
                         (flat layout: <kernel>/<kernel>-cuda_main.cu, -hip_main.cu)
source_codes/Miniapps/   Merged miniApp sources (XSBench; miniMDock kernels + Makefiles, upstream fetched by setup)
test_codes/              Small kernels used during development (not in the paper)

paper_data/              Per-trial records and spreadsheet behind the paper's results
scripts/
  reproduce_paper.py      Recomputes the paper's Tables II-V and claims from paper_data/
  setup_miniapps.sh       Stages miniApps into generated_codes/Miniapps/ for the notebook

generated_codes/         Run outputs (gitignored)
```

`test_amd_integration.py`, `hip_code_test.py` and `gpu_state_checker.py` at the top level,
and `lassi/amd_power_test.py`, `lassi/hip_compiler_test.py`, are standalone helper scripts
for AMD/HIP and GPU-state checks.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab   # open LASSI_power_pipeline_v3.ipynb
```

Requires Linux, Python 3.12+, and a GPU that exposes power telemetry: NVIDIA with `nvcc`
(power via NVML), or AMD with ROCm `hipcc` and `rocm-smi`. The reported experiments used
an NVIDIA A100 (CUDA 12.6) and an AMD MI100 (ROCm 6.4.1).

**Warning:** `requirements.txt` depends on `nvidia-ml-py` for NVIDIA power monitoring —
do not also install the `pynvml` package; the two conflict on the same `pynvml` Python
namespace.

## Running

All configuration lives in `experimental_setup()` in the notebook: the application
(`source_collection`, `source_app`; execution parameters are read from
`source_apps.json`), the LLM backend (`llm_source`) and the models for three roles
(`model` for context building and other inference, `model_coder` for code generation,
`model_judge` for the LLM-as-a-Judge), and `trial_number` / `total_trials`. Then run the
cells top to bottom. Each run writes to `generated_codes/experiment/<label>__<timestamp>/`.

For the miniApps, set `make_script = True` and run `bash scripts/setup_miniapps.sh` first:
the pipeline overwrites the working kernel file in `generated_codes/Miniapps/<app>/` with
each candidate, builds the app with its Makefile, and restores a clean
`*_orig_merged.*` copy before every trial.

## Reproducing the paper's numbers

```bash
python scripts/reproduce_paper.py              # summary
python scripts/reproduce_paper.py --show-close # also list small (e.g. Monte Carlo) differences
```

No GPU or LLM is needed. See `paper_data/README.md` for what each file contains and how
each table is computed.

## Tests

No test framework (no pytest) and no CI. The helper scripts listed above require live GPU
hardware. `scripts/reproduce_paper.py` is the only check that runs without a GPU.

## Key architecture details

- **Stages** (see the README's "How It Works"): 0 source profiling, 1 vanilla LLM
  baseline, 2 context building and planning, 3 iterative refactoring with
  self-correction, 4 termination. Stage 3's stopping counter starts at 0.2, rises by 0.2
  per non-improving iteration, resets on a new best version, and ends the stage at 1.0;
  the same value is passed as the LLM temperature where a model accepts one.
- **LLM-as-a-Judge:** compares source and refactored code, their outputs and energy
  metrics, and returns `VALID`/`INVALID`. It is a screening step, not formal verification.
- **Power and energy:** sampled every 10 ms (NVML on NVIDIA, `rocm-smi` on AMD); idle
  power is estimated before and after each run and subtracted from every sample to give
  net energy.
- **Compilation:** HeCBench kernels are compiled at runtime in `lassi/code_manager.py`
  (`nvcc -std=c++14 -Xcompiler -Wall -arch=<detected, sm_80 on A100> -O3`;
  `hipcc -std=c++14 -Wall -O3 --amdgpu-target=gfx908`). Kernel-local headers resolve via
  an `-I` flag for the kernel's source folder. MiniApps build through `make`.
- **Prompts:** all templates are centralized in `lassi/prompt_dictionary.py`; prefer
  changing them there over inline prompt edits elsewhere.
- **Per-trial record:** each trial appends a row to `lassi-ee_pipeline_data.csv` in the
  run folder (source, vanilla and LASSI-EE energy/power/runtime, Judge verdicts, iteration
  counts, reported optimizations, pipeline time). `paper_data/per_trial/` holds these
  records for the paper.

## Conventions

- No linter, formatter, type checker, or CI is configured.
- Python 3.12+ (uses the `zoneinfo` stdlib module).
- CSV result files and compiled binaries are gitignored — do not commit them. The
  exception is `paper_data/`, which is part of the release.
- `source_codes/` contains vendored benchmark source; treat it as read-only input data.
  Each vendored project keeps its own license file.
