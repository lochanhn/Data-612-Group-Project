#!/bin/bash
#SBATCH --job-name=pm25_transformer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=results/zaratan-%j.out

set -euo pipefail

module purge
module load cuda

source .venv/bin/activate
python air_quality_project.py --mode full
