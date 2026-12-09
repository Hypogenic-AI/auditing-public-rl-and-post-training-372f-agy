#!/bin/bash
#SBATCH --job-name=uar_s1_cal
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export PATH="/net/spaces/scratch/chenhao/bin:$PATH"
export PYTHONPATH="$PWD"
export STAGE1_WORKERS=14

echo "=== Host: $(hostname) | Start: $(date -u) ==="
echo "=== Step 0: Unit Tests (zero external APIs + filter + stats) ==="
.venv/bin/pytest -q tests/test_pipeline_unit.py

echo "=== Step 1: Full Stage-1 Screening across 320k+ traces ==="
.venv/bin/python -m src.run_stage1

echo "=== Step 2: Gold Calibration Benchmark (Stage-1, agy L1, agy L2 Cross-Family) ==="
.venv/bin/python -m src.calibration

echo "=== Done: $(date -u) ==="
