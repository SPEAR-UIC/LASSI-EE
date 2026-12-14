# MiniApps

The paper evaluates two miniApps in addition to the 20 HeCBench kernels: XSBench and miniMDock. For each one, the parallel kernel code was merged into a single source file, so that LASSI-EE refactors one file while the application's own build system compiles the full program (paper §III-A).

## XSBench (included)

- **Upstream:** [ANL-CESAR/XSBench](https://github.com/ANL-CESAR/XSBench), commit `ba08e5221af6106252b866e50ea123c69d31a4e2` (2024-03-11).
- **License:** MIT-style, Copyright (c) 2012-2021 Argonne National Laboratory. See [`XSBench/LICENSE`](XSBench/LICENSE).
- **Modifications:** for each of `cuda/` and `hip/`, the upstream source files were merged into a single `Main.cu` / `Main.cpp`, alongside the original header. The Makefile was reduced to build that one file. Other programming-model variants were left out.
- **Run parameters (unchanged from the paper):** `./XSBench -m event -l 1700000000`. These are also recorded in `source_apps.json`.
- `run.bat` in each folder holds the commands used on the test systems. `hip/run.bat` contains a `module load rocm/6.4.1` line specific to that cluster.

The source line counts in `source_apps.json` (2,200 CUDA, 1,472 HIP) are the values recorded with the experiments and reported in the paper.

### Running XSBench through the pipeline

The notebook builds miniApps inside `generated_codes/Miniapps/` and restores a clean copy of the merged file before every trial. To create that layout, run:

```bash
bash scripts/setup_miniapps.sh
```

Then, in `experimental_setup()` of `LASSI_power_pipeline_v3.ipynb`, set `source_collection = "Miniapps"`, `source_app = "XSBench"` and `make_script = True`. The source language (`CUDA` or `HIP`) selects the `cuda/` or `hip/` build. For the paper's AMD runs, the `XSBench` entry in `source_apps.json` pointed to `XSBench/hip`, so set its `app_folder` to `"XSBench/hip"` when running on an AMD GPU. The paper used GPT-5 as the code-generation model for both miniApps.

## miniMDock (included; HIP kernel reconstructed)

The merged CUDA kernel used in the experiments, a reconstruction of the merged HIP kernel, and the two Makefiles are in [`miniMDock/`](miniMDock/). The rest of the application is fetched from upstream ([ORNL-PE/miniMDock](https://github.com/ORNL-PE/miniMDock), GPL-2.0 and/or LGPL-2.1) by `scripts/setup_miniapps.sh`. See [`miniMDock/README.md`](miniMDock/README.md) for provenance, the reconstruction and run instructions. Build notes from the experiments are in [`miniMDock_CUDA_tutorial.md`](miniMDock_CUDA_tutorial.md).
