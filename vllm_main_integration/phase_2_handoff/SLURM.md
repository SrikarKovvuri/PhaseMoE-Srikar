# One-GPU replication on Columbia Slurm

Columbia lists L40, RTX A6000 and H100 hardware on Insomnia. L40S is a distinct product. Confirm available GPU types and your group's allowed partitions on the login node. The profiles validate the actual CUDA device name and compute capability before measurement. All three cross-device profiles are unmeasured in Phase 1. [Columbia CUIT facility inventory](https://www.cuit.columbia.edu/shared-research-computing-facility) · [Columbia HPC training and GPU models](https://www.cuit.columbia.edu/rcs/training/introtohpc2025).

```bash
sinfo -o '%P %G %f %l'
sacctmgr show assoc where user="$USER" format=Account,Partition,QOS
module avail cuda
```

The site publishes current submission syntax and examples for allocating GPU resources. [Insomnia hardware](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145136) and [Insomnia Slurm examples](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145126).

Check out the exact PhaseMoE report commit on shared storage. Download the pinned OLMoE revision once into scratch while network access is available. Use a Linux Python environment with the exact pinned vLLM wheel for the target platform or build the pinned Git tree for the allocation's compute capability. Match the torch/CUDA ABI to the cluster driver. Record the module list, wheel SHA and extension provenance before timing. Use the environment verifier documented in the integration report. Store both the stock environment and the separately patched candidate. [Exact wheel installation, CUDA ABI and import verification commands](../environment/README.md). CUDA build modules and account, partition and GRES names depend on the allocation.

```bash
export REPO="$PWD" ENV_DIR="$SCRATCH/phase1-env" SNAPSHOT="$SCRATCH/olmoe-0924" RESULTS="$SCRATCH/phasemoe-results"
export DEVICE=l40  # rtx-a6000 or h100 for the other two runs
# Set ACCOUNT, PARTITION and GPU_GRES to values reported by your site.
# GPU_GRES is the full type/count expression, e.g. gpu:<site-type>:1.
"$ENV_DIR/bin/python" -m vllm_main_integration.phase_2_handoff.run_device \
  --device "$DEVICE" --snapshot "$SNAPSHOT" --output "$RESULTS/example" --dry-run
sbatch --account="$ACCOUNT" --partition="$PARTITION" --gres="$GPU_GRES" \
  --export=ALL vllm_main_integration/phase_2_handoff/layer.sbatch
```

Profiles in [devices](devices) declare the expected GPU, layers, timed rounds and candidate configuration catalog. Copy a profile and pass `--profile` or override `--tiles` to test another catalog. Tune separately on each GPU with equal budgets on unchanged and candidate paths. Freeze choices before held-out testing. Record the automatic expert backend on each architecture. If the implementation selected by the model differs from the Triton path, retain that automatic backend as a production competitor and label forced Triton separately. The SM89 experimental guard falls back on Ampere and Hopper. Any newly enabled architecture needs the same numerical, fallback and performance gates.

Use the [serving protocol](SERVING.md) after a device passes the resident-layer checks.

The launcher first measures automatic stock execution at T2 and T8 on all three model depths. It records the selected backend in auto-backend.json. A non-Triton automatic backend ends that run after the stock measurements. A Triton backend continues through development tuning, interleaved strategy selection, correctness stress, held-out confirmation, fallback shapes, the overlap sweep, tracing and cache sensitivity. Each device plan was dry-run locally and the Slurm submission script passed bash syntax checking. Cluster allocation and execution remain for Phase 2.
