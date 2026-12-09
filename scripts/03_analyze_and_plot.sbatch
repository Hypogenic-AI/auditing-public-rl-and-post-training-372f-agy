#!/bin/bash
#SBATCH --job-name=uar_analyze
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export PYTHONPATH="$PWD"

echo "=== Host: $(hostname) | Start: $(date -u) ==="
.venv/bin/python -m src.analyze_and_plot
.venv/bin/python -m src.print_casebook_md
echo "=== Done: $(date -u) ==="
