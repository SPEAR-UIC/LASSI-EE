# Paper data

This folder holds the experimental records behind the results reported in:

> M. T. Dearing, Y. Tao, X. Wu, Z. Lan, V. Taylor, "LASSI-EE: LLM-based automated refactoring of parallel scientific codes for energy efficiency," *Proceedings of the 3rd International Workshop on Energy Efficiency with Sustainable Performance (EESP '26), held with SC26* (Nov. 2026). DOI: [10.1109/SCW72768.2026.00196](https://doi.ieeecomputersociety.org/10.1109/SCW72768.2026.00196)

To recompute the paper's tables and main numeric claims from these records and compare them with the printed values, run from the repository root:

```bash
python scripts/reproduce_paper.py
```

It needs only `pandas` and `numpy`, and it does not need a GPU or an LLM.

## Contents

| Path | What it is | Paper elements |
|---|---|---|
| `per_trial/` | 44 CSV files, one per application and GPU (22 applications × NVIDIA A100 / AMD MI100). Each has 30 rows, one per independent trial (1,320 trials total). These are the `lassi-ee_pipeline_data.csv` records the pipeline writes, merged across run parts. | Tables II–V, Fig. 3, §IV–V |
| `paper_values/` | Numbers transcribed from the published Tables IV and V, used by `scripts/reproduce_paper.py` for comparison. | Tables II–V |
| `Compiled_Metrics_Data.xlsx` | The authors' spreadsheet the paper's tables were copied from. Its "Ave Performance" tab feeds Tables II and IV, and its "@k Metrics" tab feeds Tables III and V and the pass@k values. | Tables II–V |
| `original_analysis/unified_metrics_analyzer.py` | The original analysis script that computed pass@k and energy-reduction@k for the spreadsheet. It is included as it was used. It expects `.xlsx` inputs in `data/o4-mini/` and a per-application filter set in the script. `scripts/reproduce_paper.py` is the self-contained replacement. | Tables III and V |

File names follow `lassi-ee_pipeline_data_<GPU>_<code-generation model>_<application>.csv`. `o4mini` marks the 20 HeCBench applications and `gpt5` the two miniApps (XSBench, miniMDock). GPT-4.1 was the LLM-as-a-Judge for all of them. The application `stu-matrix-rotate` appears as "matrix-rotate" in the paper.

## Key columns

| Column | Meaning |
|---|---|
| `source_v0_*` | Source code: net energy (J), average power (W) and runtime (s) |
| `base_v1_*` | Vanilla LLM refactoring (Stage 1), with its screening verdict in `base_v1_valid` |
| `lassiee_*` | Best LASSI-EE version for the trial, with its verdict in `lassiee_valid` |
| `lassiee_optimization_methods` | Optimizations the LLM reported for the best version. `None` (HeCBench runs) or `SOURCE` (miniApp runs) means the source code remained the best version. |
| `lassiee_selfcorrections`, `lassiee_eeiterations` | Self-correction and energy-efficiency iterations that produced the best version |
| `pipeline_runtime_min` | Wall-clock time of the trial |

`VALID` means the code compiled, ran, and passed LLM-as-a-Judge screening. It is not a formal verification of correctness.

## How the paper's numbers are computed

- **Tables II and IV, source columns:** the mean over all 30 trials.
- **Tables II and IV, LASSI-EE columns:** the mean over the trials that were `VALID` and where LASSI-EE kept a generated version, meaning `lassiee_optimization_methods` is not `None` / `SOURCE`. The pass rate is the share of `VALID` trials. The best-trial columns come from the `VALID` trial with the lowest `lassiee_energy_diff`. Pipeline time is the mean over all 30 trials.
- **Tables III and V (energy-reduction@*k*, Eq. 1):** pass@*k* over the 30 trials times the expected best clipped reduction among *k* passing candidates. The reduction is measured against the mean source energy. The paper's values were estimated by an unseeded Monte Carlo simulation (`original_analysis/`). `scripts/reproduce_paper.py` computes the same expectation exactly, so its *k* = 3 and *k* = 5 values differ from the printed ones by up to about 3 pp per application (more for the Δ columns, which combine two estimates). The *k* = 1 values agree within rounding.

## Notes on agreement with the paper

`scripts/reproduce_paper.py` compares 879 printed values and reports each one as MATCH, CLOSE (small, e.g. Monte Carlo noise), KNOWN or DIFF. With the data in this folder, all values are MATCH or CLOSE except one known item. The keogh / A100 source row in Table IV (391.1 J, 8.6 W) was averaged in the spreadsheet over a subset of the trials. The mean over all 30 trials is 372.2 J and 8.3 W. That moves keogh / A100's energy change from −8.9% to about −4.3%, and the A100 cross-application average energy change from −33.9% to −33.7%.

Two per-trial measurements are zero because of a failed measurement: the source energy of keogh / A100 trial 12 and lid-driven-cavity / A100 trial 4. They are kept as recorded, as in the paper's averages (apart from the keogh / A100 Table IV row above).

Figure 4's optimization categories were assigned by LLM-assisted sorting and manual review. They are not reproduced here, although the reported optimizations are in `lassiee_optimization_methods`.
