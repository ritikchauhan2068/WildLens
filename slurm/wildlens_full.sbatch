#!/bin/bash
# =============================================================================
# FULL-SCALE WildLens run on PARAM Shavak, as one SLURM job.
#
#     sbatch slurm/wildlens_full.sbatch      submit the job
#     squeue -u $USER                        is it waiting / running?
#     tail -f wildlens_<jobid>.out           watch the output live
#     scancel <jobid>                        stop it
#
# Run slurm/setup_paramshavak.sh once before this.
#
# What it does: the same steps as the Colab notebook, with more data:
#   seasons 1-6, up to 2500 training + 350 validation sequences per species
#   (about 40-45k photos, saved at 800 px, about 5-6 GB), more epochs.
#
# The whole run takes longer than one job may run, so it runs in PARTS: each part
# queues the next one, which starts only if this part stops early (time limit or
# crash). Downloads, MegaDetector and training continue where they stopped, and
# finished steps are skipped. At most 10 parts. To stop everything:  scancel -n wildlens
# If a step fails with "CUDA out of memory", another user filled the GPU; the next
# part tries again.
# =============================================================================

# ---- what we ask SLURM for (lines starting with #SBATCH are read by sbatch)
#SBATCH --job-name=wildlens
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu            # PARAM Shavak's only partition (one node, 2 shared GPUs)
#SBATCH --cpus-per-task=8          # CPU cores: the most the student QOS allows
#SBATCH --mem=32G                  # RAM: the most the student QOS allows (enough for the label tables)
#SBATCH --gres=gpu:1               # one GPU: SLURM chooses it and sets CUDA_VISIBLE_DEVICES
#SBATCH --qos=student              # our QOS: max 12 hours, 8 CPUs, 32 GB, 1 GPU, 1 running job
#SBATCH --time=12:00:00            # run time of one part (the student limit)
#SBATCH --output=wildlens_%j.out   # log file in the folder you submit from (%j = job id)

set -euo pipefail                  # stop at the first error

PROJECT=$HOME/wildlens
cd "$PROJECT"
source "$HOME/wl_env/bin/activate"

# ---- settings
export WILDLENS_DATA=$PROJECT/data             # images, crops, index
export WILDLENS_RUNS=$PROJECT/runs             # trained models + evaluation results
export HF_HOME=$PROJECT/cache/huggingface      # models downloaded by the setup script
export TMPDIR=$PROJECT/cache/tmp               # MegaDetector weights live here
export HF_HUB_OFFLINE=1                        # use the downloaded models, don't go online
D=$WILDLENS_DATA
R=$WILDLENS_RUNS
CKPT=$R/resnet50/best.pt
LLM=Qwen/Qwen2.5-1.5B-Instruct

# GPU: inside the job SLURM has already given us one GPU (CUDA_VISIBLE_DEVICES), and we keep it.
# Only when the script runs outside SLURM do we pick the GPU with the most free memory ourselves.
ASSIGNED_GPU=${CUDA_VISIBLE_DEVICES:-}
use_free_gpu() {   # usage: use_free_gpu <GB needed>
    if [ -n "$ASSIGNED_GPU" ]; then
        export CUDA_VISIBLE_DEVICES=$ASSIGNED_GPU
        echo "using GPU $ASSIGNED_GPU (assigned by SLURM); its memory right now:"
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
        return
    fi
    local gpu
    gpu=$(python pick_gpu.py --need-gb "$1")      # reads nvidia-smi; stops the job if no GPU is visible
    export CUDA_VISIBLE_DEVICES=$gpu
}
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), started $(date)"

# ---- AUTO-CONTINUE: queue the next part now. "afternotok" = start only if this job does
# NOT end OK (it hit the time limit or crashed). If this part finishes, we cancel it at the end.
PART=${PART:-1}
NEXT=""
if [ -n "${SLURM_JOB_ID:-}" ] && [ "$PART" -lt 10 ]; then
    NEXT=$(sbatch --parsable --dependency=afternotok:"$SLURM_JOB_ID" --export=ALL,PART=$((PART + 1)) \
           slurm/wildlens_full.sbatch)
    echo "This is part $PART. Part $((PART + 1)) is queued as job $NEXT and starts only if this part stops early."
fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

disk() { echo "---- disk used by the project: $(du -sh "$PROJECT" | cut -f1) (quota 20 GB)"; }

# ---- STEP 1: download labels + photos (the node has internet)
if [ ! -f "$D/manifest.csv" ]; then
    python step1_download_data.py --seasons 1 2 3 4 5 6 --per-species 2500 --val-per-species 350 \
        --empty 3000 --image-size 800 --workers 16
fi
disk

# ---- STEP 2: MegaDetector boxes on every photo (GPU, resumable)
if [ ! -f "$D/md_results.json" ]; then
    use_free_gpu 8
    python step2_run_megadetector.py --batch-size 8
fi

# ---- STEP 3: crops + detection evaluation, then delete training photos (keeps crops)
if [ ! -f "$D/crops/crops.csv" ]; then
    python step3_make_crops.py
fi
python evaluate_detection.py --split val
python free_disk_space.py --delete
disk

# ---- STEP 4: train the classifier (transfer learning from ImageNet)
# batch 64 with mixed precision needs about 6-8 GB of GPU memory
use_free_gpu 10
if [ ! -f "$R/resnet50/history.csv" ]; then       # history.csv is written when training is complete
    python step4_train_classifier.py --model resnet50 --epochs 15 --batch-size 64 --workers 6
fi
python evaluate_classifier.py --checkpoint "$CKPT"
python evaluate_anomalies.py --split val

# Optional CNN vs Vision Transformer comparison: submit with  RUN_VIT=1 sbatch slurm/wildlens_full.sbatch
if [ "${RUN_VIT:-0}" = "1" ] && [ ! -f "$R/vit_small/history.csv" ]; then
    use_free_gpu 10
    python step4_train_classifier.py --model vit_small --epochs 15 --batch-size 64 --workers 6
    python evaluate_classifier.py --checkpoint "$R/vit_small/best.pt"
fi

# ---- STEP 5: RAG indexes (sentence embeddings + TF-IDF baseline)
python step5_build_rag_index.py --method embeddings
python step5_build_rag_index.py --method tfidf --out "$D/rag_index_tfidf"

# ---- STEP 6: full pipeline on the validation photos, with LLM summaries
OUT=$PROJECT/outputs/full_run
use_free_gpu 6                     # classifier + Qwen2.5-1.5B
python run_folder.py "$D/images" --manifest "$D/manifest.csv" --checkpoint "$CKPT" \
    --detections "$D/md_results.json" --rag-index "$D/rag_index" --llm "$LLM" --limit 2000 --out "$OUT"

# ---- STEP 7: NLP evaluation + a few example questions
python evaluate_rag.py --index "$D/rag_index" --records "$OUT/records.jsonl"
python evaluate_rag.py --index "$D/rag_index_tfidf" --records "$OUT/records.jsonl"
python ask.py "$OUT/records.jsonl" "How many zebras were seen at night?" --llm "$LLM"
python ask.py "$OUT/records.jsonl" "Which site had the most elephants?"

disk
if [ -n "$NEXT" ]; then scancel "$NEXT"; fi       # everything is done: the next part is not needed
echo "Finished $(date). Results: $R and $OUT"
