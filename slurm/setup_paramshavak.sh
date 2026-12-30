#!/bin/bash
# =============================================================================
# ONE-TIME SETUP on PARAM Shavak (log in with  ssh YOUR_LOGIN@SHAVAK_ADDRESS ). Needs internet:
#
#     cd ~/wildlens
#     bash slurm/setup_paramshavak.sh
#
# It makes a Python environment, installs the libraries and downloads every
# model once, so the GPU job later does not need internet.
#
# Disk: our quota is 20 GB (soft) / 25 GB (hard). This setup uses about 10 GB:
#   Python env with PyTorch for CUDA 12.8 .... ~7 GB
#   Qwen2.5-1.5B (LLM) ....................... ~3 GB
#   MegaDetector, ResNet-50, ViT, MiniLM ..... ~0.6 GB
# That leaves about 10 GB for images and crops (see wildlens_full.sbatch).
# =============================================================================
set -euo pipefail                       # stop at the first error

PROJECT=$HOME/wildlens                  # where you unzipped wildlens.zip
ENV=$HOME/wl_env                        # the Python virtual environment
cd "$PROJECT"

python3 --version                       # PARAM Shavak has Python 3.12: fine

# 1. Virtual environment = a private folder of Python libraries just for this project
python3 -m venv "$ENV"
source "$ENV/bin/activate"
pip install --no-cache-dir --upgrade pip      # --no-cache-dir: don't keep a copy of every download (saves GBs)

# 2. PyTorch built for CUDA 12.8. The RTX PRO 5000 (Blackwell) GPUs need cu128 or newer.
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -r requirements.txt
# MegaDetector without its dependency list: its yolov5 package pins an old protobuf we don't need.
# pip then prints warnings about fire / tensorboard / opencv-python / protobuf: those are expected.
pip install --no-cache-dir --no-deps megadetector==10.0.29 ultralytics-yolov5==0.1.1
pip install --no-cache-dir jupyterlab          # to open notebooks/wildlens_paramshavak.ipynb

# 3. Keep all downloaded models inside the project folder
export HF_HOME=$PROJECT/cache/huggingface     # Hugging Face models (timm weights, MiniLM, Qwen)
export TMPDIR=$PROJECT/cache/tmp              # MegaDetector saves its weights in $TMPDIR
mkdir -p "$HF_HOME" "$TMPDIR"

# 4. Download each model once
python -c "import timm; timm.create_model('resnet50.a1_in1k', pretrained=True); timm.create_model('vit_small_patch16_224.augreg_in21k_ft_in1k', pretrained=True)"
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', allow_patterns=['*.json', '*.safetensors', '*.txt'])"
python -c "from megadetector.detection.run_detector import load_detector; load_detector('MDV5A')"

# 5. Check that PyTorch can see the GPUs
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
du -sh "$ENV" "$PROJECT/cache"
echo "Setup done. Next: sbatch slurm/wildlens_full.sbatch   (or open notebooks/wildlens_paramshavak.ipynb)"
