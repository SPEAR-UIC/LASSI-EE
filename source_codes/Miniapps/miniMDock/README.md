# miniMDock (merged kernels)

miniMDock is a mini-application of AutoDock-GPU for protein–ligand docking. For the LASSI-EE experiments, its GPU kernel sources were merged into one file per programming model, so that LASSI-EE refactors a single file while miniMDock's own Makefile builds the full program (paper §III-A).

This folder holds only the files that differ from upstream. `scripts/setup_miniapps.sh` downloads the rest of the application (host code, inputs, build system) and adds these files on top.

## Upstream

- Repository: [ORNL-PE/miniMDock](https://github.com/ORNL-PE/miniMDock), commit `5f95f30031c7150684d1e389806d602143d26566` (2022-06-02). This is the commit used in the experiments.
- License: miniMDock is available under the GNU GPL version 2 and/or the GNU LGPL version 2.1. The kernel files carry the LGPL-2.1-or-later notice. The full license texts are in [`LICENSE.GPL-2.0`](LICENSE.GPL-2.0) and [`LICENSE.LGPL-2.1`](LICENSE.LGPL-2.1). These files are not covered by the repository's Apache-2.0 license.

## Files

| File | What it is |
|---|---|
| `device/cuda/kernels_orig_merged.cu` | **The merged CUDA kernel used in the experiments (NVIDIA A100).** It is upstream `device/cuda/kernels.cu` with its seven `#include "*.cu"` kernel files inlined, plus section-header comments. Its code is identical to upstream. The only change from the file that was run is that three `#include` lines with absolute paths on the test system now use plain file names (`defines.h`, `calcenergy.h`, `GpuData.h`), which the Makefile's include path resolves. |
| `device/hip/kernels_orig_merged.cpp` | **A reconstruction of the merged HIP kernel used on the AMD MI100.** The original file was not preserved. See below. |
| `Makefile.Cuda` | Upstream `Makefile.Cuda` with compute capability 80 (A100) added to `TARGETS`, as used in the experiments. |
| `Makefile.Hip.Amd` | Upstream `Makefile.Hip.Amd` with `-D__HIP_PLATFORM_AMD__` (required by ROCm 6) in place of `-D__HIP_PLATFORM_HCC__`, and the binary named `autodock_gpu_64wi`, the name the pipeline runs. These are the changes the experiments needed. The file itself was not preserved, so it is reconstructed from those requirements. |

## How the HIP kernel was reconstructed

The merged CUDA kernel turned out to be exactly upstream's CUDA kernel code, merged into one file. The same edits were therefore applied to upstream's HIP kernel files (`device/hip/`): the same inlining, the same section comments, and a header and footer naming it the HIP version. The result:

- **Code identical to upstream's HIP kernels.** Ignoring comments and `#include` lines, all 1,530 code lines match.
- **Matches what the AMD runs started from.** 91% of its lines appear in most of the 32 first-attempt (vanilla LLM) refactorings saved from the MI100 runs. For comparison, the genuine CUDA original scores 92% against its own runs.

The reconstruction has not yet been compiled on an AMD GPU. If you find a problem building it with ROCm, please open an issue.

## Running miniMDock through the pipeline

1. Run `bash scripts/setup_miniapps.sh` from the repository root. It clones upstream into `generated_codes/Miniapps/miniMDock/` at the pinned commit and adds these files.
2. In `experimental_setup()` of `LASSI_power_pipeline_v3.ipynb`, set `source_collection = "Miniapps"`, `source_app = "miniMDock"` and `make_script = True`, and set `source_lang`/`target_lang` to `"CUDA"` or `"HIP"`.
3. Make sure the build can find your GPU toolkit:
   - **CUDA:** the pipeline sets `GPU_INCLUDE_PATH=/usr/local/cuda/include` and `GPU_LIBRARY_PATH=/usr/local/cuda/lib64` for the build. If your CUDA toolkit is elsewhere, make `/usr/local/cuda` point to it, or add its `lib64` folder (and the one holding `libcurand`) to `LIBRARY_PATH` before starting Jupyter.
   - **HIP:** export `GPU_INCLUDE_PATH`, `GPU_LIBRARY_PATH` and `HIP_PLATFORM=amd` before starting Jupyter (see [`../miniMDock_CUDA_tutorial.md`](../miniMDock_CUDA_tutorial.md)). Also check the `HIP_PATH=/opt/rocm-6.3.3` value in the notebook's HIP `code_compiler_kwds` against your ROCm installation.

The pipeline builds with `make API=CUDA DEVICE=GPU CARD=NVIDIA NUMWI=64` (or `API=HIP ... CARD=AMD`) and runs `bin/autodock_gpu_64wi -lfile ./input/7cpa/7cpa_ligand.pdbqt -nrun 250`. The paper used GPT-5 as the code-generation model for the miniApps.
