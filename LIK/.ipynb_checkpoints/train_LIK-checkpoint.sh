#!/bin/bash
#!/usr/bin/env python3.8

# hyperparameters
# --sp_ds_scale  -> downsample ratio (raw resolution is 128 *128)
# --model_dir  ->  output path


python train_LIK.py --bacth_size 1 --model_name  LIK_ds1 --dataset bike --num_save 300 --sp_ds_scale 1 --model_dir ./output --num_epoch 50 --mask --opter 'adamw'
