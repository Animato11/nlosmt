#!/bin/bash
# hyperparameters
# --sp_ds_scale  -> downsample ratio (raw resolution is 128 *128)
# --model_dir  ->  output path

python train.py \
--bacth_size 1 \
--model_name  Under_scanning_ds8 \
--dataset bike \
--num_save 300 \
--sp_ds_scale 1 \
--model_dir output \
--po_scale 0 \
--kl_scale 1 \
--nlm_scale 1e-5 \
--tv3d_scale 1e-6 \
--num_epoch 50 \
--mask
