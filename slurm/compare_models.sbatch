#!/bin/bash
# =============================================================================
# CNN vs Vision Transformer comparison: trains ViT-small and EfficientNet-B0 on the
# SAME crops as ResNet-50 (no new download, no MegaDetector), evaluates both, and
# prints one comparison table. runs/resnet50 is not touched.
#
#     sbatch slurm/compare_models.sbatch
#     tail -f compare_<jobid>.out
#
# About 1-2 hours. If it stops, submit again: a finished model is skipped and a
# half-trained one continues from its last epoch.
# =============================================================================
#SBATCH --job-name=wl_compare
#SBATCH --partition=gpu
#SBATCH --qos=student              # max 12 hours, 8 CPUs, 32 GB, 1 GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1               # SLURM chooses the GPU
#SBATCH --time=06:00:00
#SBATCH --output=compare_%j.out

set -euo pipefail
PROJECT=$HOME/wildlens
cd "$PROJECT"
source "$HOME/wl_env/bin/activate"
export WILDLENS_DATA=$PROJECT/data
export WILDLENS_RUNS=$PROJECT/runs
export HF_HOME=$PROJECT/cache/huggingface      # EfficientNet weights download here once (~20 MB)
echo "Job ${SLURM_JOB_ID:-none} started $(date), GPU ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true

# Same settings as ResNet-50 (15 epochs, batch 64, same augmentation), so the comparison is fair.
for MODEL in vit_small efficientnet_b0; do
    if [ ! -f "runs/$MODEL/history.csv" ]; then          # history.csv = training complete
        python step4_train_classifier.py --model "$MODEL" --epochs 15 --batch-size 64 --workers 6
    fi
    python evaluate_classifier.py --checkpoint "runs/$MODEL/best.pt"
done

echo "================ MODEL COMPARISON ================"
python compare_models.py
echo "Finished $(date)"
