#!/bin/bash
#SBATCH --job-name=uar_stage2
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export PATH="/net/spaces/scratch/chenhao/bin:$PATH"
export PYTHONPATH="$PWD"
export MAX_L1_CANDIDATES=1360
export AGY_WORKERS=4

echo "=== Host: $(hostname) | Start: $(date -u) | MAX_L1_CANDIDATES=$MAX_L1_CANDIDATES | AGY_WORKERS=$AGY_WORKERS ==="
echo "=== Step 2.1: Fast Stage-2 agy L1 (claude-sonnet-5-5-low) + Control + Full L2 (sonnet-5.5-med & neon-high) ==="
.venv/bin/python -m src.run_stage2

echo "=== Step 2.2: Statistical Analysis, Regressions, Plots & Casebook ==="
.venv/bin/python -m src.analyze_and_plot
.venv/bin/python -m src.print_casebook_md

echo "=== Done: $(date -u) ==="
