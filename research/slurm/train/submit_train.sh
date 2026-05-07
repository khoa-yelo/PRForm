#!/bin/bash
#SBATCH --job-name=genus_train
#SBATCH --output=logs/train_genus_%j.out
#SBATCH --error=logs/train_genus_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=4

mkdir -p logs

# eval "$(micromamba shell hook --shell bash)"
# micromamba activate py312_PRForm

# check cuda is available
if ! nvidia-smi > /dev/null 2>&1; then
    echo "CUDA is not available"
    exit 1
fi
# check pytoch cuda is available
if ! python -c "import torch; print(torch.cuda.is_available())" > /dev/null 2>&1; then
    echo "PyTorch CUDA is not available"
    exit 1
fi
python train.py \
    --train_data /projects/m000151/khoa/repos/PRForm/training_data/training_data_genus_block/train.h5 \
    --val_data /projects/m000151/khoa/repos/PRForm/training_data/training_data_genus_block/val.h5 \
    --output_dir /projects/m000151/khoa/repos/PRForm/training_data/training_data_genus_block/outputs \
    --batch_size 36 \
    --num_epochs 50 \
    --learning_rate 0.001 \
    --flank 5000 \
    --mid_channels 32 \
    --dropout 0.4 \
    --warmup_epochs 5 \
    --augment \
    --pos_weight 2.0 \
    --seed 42 