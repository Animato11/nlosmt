import os
import sys
import time
import numpy as np
import argparse
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from torch.utils.data import DataLoader, SequentialSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import logging
from util.LFEDataset import LFEDataset, NLOSDataset
from util.ParseArgs import get_args_parser
from util.SaveChkp import save_checkpoint
from LIK.Train import train
# from models import embedfeature
from LIK.deepvoxel_tf_fliter_og import DeepVoxels,Regularization

cudnn.benchmark = True

def update_parse_args(opt):
    today = datetime.today()
    opt.model_dir += opt.model_name + "_" + str(today.year) + "_" + str(today.month) + str(today.day)
    if not os.path.exists(opt.model_dir):
        os.makedirs(opt.model_dir, exist_ok=True)
    if opt.param_store:
        args_dict = opt.__dict__
        config_bk_pth = opt.model_dir + "/config_bk.txt"
        with open(config_bk_pth, "w") as cbk_pth:
            cbk_pth.writelines("------------------Start------------------" + "\n")
            for key, valus in args_dict.items():
                cbk_pth.writelines(key + ": " + str(valus) + "\n")
            cbk_pth.writelines("------------------End------------------" + "\n")
        print("Config file load complete! \nNew file saved to {}".format(config_bk_pth))
    return opt

def main(opt):
    opt = update_parse_args(opt)
    device = torch.device(opt.device)
    print("+++++++++++++++++++++++++++++++++++++++++++")
    print(opt)
    print("Current main process GPUs: {}".format((opt.loc_rank)))
    print("Number of available GPUs: {} {}".format(torch.cuda.device_count(), torch.cuda.get_device_name(torch.cuda.current_device())))
    print("Number of Encoder-Decoders: {}".format(opt.num_coders))
    print("+++++++++++++++++++++++++++++++++++++++++++")
    
    print("Loading training and validation data...")
    seed = opt.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if logging.root: del logging.root.handlers[:]
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(opt.model_dir + '/train.log'),
            logging.StreamHandler()
        ],
        format='%(relativeCreated)d:%(levelname)s:%(process)d-%(processName)s: %(message)s'
    )
    logging.info('='*80)
    logging.info(f'Start of experiment: {opt.model_name}')
    logging.info('='*80)
    logging.info("Loading training and validation data...")
    
    if opt.dataset == 'bike':
        folder_path = ['./bike']
        shineness = [0]
        logging.info(folder_path[0])
        train_data = LFEDataset(root=folder_path, shineness=shineness, for_train=True, ds=1, clip=512, size=256, scale=1, background=[0.05, 2], target_size=128, target_noise=0.01, color='gray', sp_ds=opt.sp_ds_scale, mask=opt.mask)
        val_data = LFEDataset(root=folder_path, shineness=shineness, for_train=False, ds=1, clip=512, size=256, scale=1, background=[0.05, 2], target_size=128, target_noise=0.01, color='gray', sp_ds=opt.sp_ds_scale, mask=opt.mask)
    else:
        root_path = './bike'
        logging.info(root_path)
        train_data = NLOSDataset(root=root_path, split=True, ds=1, clip=512, size=128, d_s=opt.sp_ds_scale, background=0, target_size=128, target_noise=0.01, color='gray', mask=opt.mask)
        val_data = NLOSDataset(root=root_path, split=False, ds=1, clip=512, size=128, d_s=opt.sp_ds_scale, background=0, target_size=128, target_noise=0.01, color='gray', mask=opt.mask)
    
    logging.info(len(train_data))
    logging.info(len(val_data))
    
    # DataLoader 加载数据，设置 pin_memory=True，确保数据传输到 GPU 上
    train_loader = DataLoader(train_data, sampler=RandomSampler(train_data), batch_size=opt.bacth_size, num_workers=opt.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_data, sampler=SequentialSampler(val_data), batch_size=opt.bacth_size, num_workers=opt.num_workers, pin_memory=True)
    
    print("Load training and validation data complete!")
    print("+++++++++++++++++++++++++++++++++++++++++++")
    
    print("Constructing Models...")
#     1.-----------------
    # model = embedfeature.EmbedFeatureModel_MUL_gray_former_mask_refine(basedim=3, in_ch=1, out_ch=1, spatial=64, tlen=256, bin_len=0.02, views=1, wall_size=2, sp_ds_scale=opt.sp_ds_scale)
#     2.-----------------
    model = DeepVoxels(
        nf0=1,
        in_channels=1,
        out_channels=2,
        img_sidelength=128,
        grid_dim=64,
        mode='tfpf_og_multikernel')
    # dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # model = model.to(dev)

    
    # 将模型移动到 GPU 上
    model=model.to(device)
    
    logging.info("Models constructed complete on SINGLE GPU!")
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("Total Numbers of parameters are: {}".format(num_params))
    logging.info("+++++++++++++++++++++++++++++++++++++++++++")
    
    params = filter(lambda p: p.requires_grad, model.parameters())
    if opt.opter == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(0.5, 0.99), weight_decay=0.01)
    else:
        # optimizer = torch.optim.Adam(params, lr=opt.lr_rate)
        optimizer = torch.optim.Adam(params, lr=0.0002, betas=(0.5, 0.999))
    
    n_iter = 0
    start_epoch = 1
    items = ["ALL", "KL", "L2intensity", "nlm", "spa", "TV","L2depth"]
    train_loss = {items[0]: [], items[1]: [], items[2]: [], items[3]: [], items[4]: [], items[5]: []}
    val_loss = {items[0]: [], items[1]: [], items[2]: [], items[3]: [], items[4]: [], items[5]: []}
    logWriter = SummaryWriter(opt.model_dir + "/")
    logging.info("Parameters initialized")
    logging.info("+++++++++++++++++++++++++++++++++++++++++++")
    
    if opt.resume:
        if os.path.exists(opt.resmod_dir):
            print("Loading checkpoint from {}".format(opt.resmod_dir))
            checkpoint = torch.load(opt.resmod_dir, map_location="cpu")
            
            try:
                start_epoch = checkpoint['epoch']
                print("Loaded and update start epoch: {}".format(start_epoch))
            except KeyError as ke:
                start_epoch = 1
                print("No epcoh info found in the checkpoint, start epoch from 1")
            
            try:
                n_iter = checkpoint["n_iter"]
                print("Loaded and update start iter: {}".format(n_iter))
            except KeyError as ke:
                n_iter = 0
                print("No iter number found in the checkpoint, start iter from 0")

            try:
                opt.lr_rate = checkpoint["lr"]
            except KeyError as ke:
                print("No learning rate info found in the checkpoint, use initial learning rate:")
            
            model.load_state_dict(checkpoint['state_dict'])
            print("Loaded and update model states!")

            for g in optimizer.param_groups:
                g["lr"] = opt.lr_rate
                print("Loaded learning rate!")
            
            print("Checkpoint load complete!!!")

        else:
            print("No checkPoint found at {}!!!".format(opt.resmod_dir))
            sys.exit("NO FOUND CHECKPOINT ERROR!")

    else:
        print("Do not resume! Use initial params and train from scratch.")

    print("Start training...")
    for epoch in range(start_epoch, opt.num_epoch):
        print("Epoch: {}, LR: {}".format(epoch, optimizer.param_groups[0]["lr"]))

        model, optimizer, n_iter, train_loss, val_loss, logWriter = \
            train(model, train_loader, val_loader, optimizer, epoch, n_iter, train_loss, val_loss, opt, logWriter, logging)
            
        save_checkpoint(n_iter, epoch, model, optimizer, file_path=opt.model_dir+"/epoch_{}_{}_END.pth".format(epoch, n_iter))

        print("End of epoch: {}. Checkpoint saved!".format(epoch))

if __name__=="__main__":
    opt = get_args_parser()
    main(opt)
