import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm
import torch.nn as nn
import util.SetDistTrain as utils
import numpy as np
from LIK.Validate import test_on_align_cvpr, validate, test_on_align_fk, test_on_align_fk_10min

cudnn.benchmark = True
lsmx = torch.nn.LogSoftmax(dim=1)
smx = torch.nn.Softmax(dim=1)
dtype = torch.cuda.FloatTensor
items = ["ALL", "L2intensity", "L2depth"]


def tv(x):
    return torch.sum(torch.abs(x[:, :, :, :, :-1] - x[:, :, :, :, 1:])) + \
           torch.sum(torch.abs(x[:, :, :, :-1, :] - x[:, :, :, 1:, :]))


def tv_3d(x):
    return torch.sum(torch.abs(x[:, :, :, :, :-1] - x[:, :, :, :, 1:])) + \
           torch.sum(torch.abs(x[:, :, :, :-1, :] - x[:, :, :, 1:, :])) + \
           torch.sum(torch.abs(x[:, :, :-1, :, :] - x[:, :, 1:, :, :]))


def sparisty(x):
    return torch.sum(torch.abs(x))


def uncertainty_loss(rot_view_inv_vars):
    return torch.sum(torch.abs(rot_view_inv_vars[1, ...] - rot_view_inv_vars[0, ...])) + \
           torch.sum(torch.abs(rot_view_inv_vars[2, ...] - rot_view_inv_vars[0, ...])) + \
           torch.sum(torch.abs(rot_view_inv_vars[3, ...] - rot_view_inv_vars[0, ...]))


def train(model, train_loader, val_loader, optimer, epoch, n_iter,
          train_loss, val_loss, params, logWriter, logging):
    total_cost = 0
    for sample in tqdm(train_loader):
        model.train()
        # load data and train the network
        M_mea, raw_mea, dep_gt, img_gt = sample["ds_meas"].type(dtype), sample["raw_meas"].type(dtype), sample[
            "dep_gt"].type(dtype), sample["img_gt"].type(dtype)
        tbe = 0
        tlen = 256
        inten_re = model(M_mea,[tbe, tbe, tbe], [tbe + tlen, tbe + tlen, tbe + tlen])
        inten_re = (inten_re + 1) / 2   #归一化处理
        int_re = inten_re[0, 0]    #提取后两个维度
        int_re = int_re.unsqueeze(0).unsqueeze(0)  #扩展维度
        dep_re = inten_re[0, 1]
        dep_re = dep_re.unsqueeze(0).unsqueeze(0)
        # print(int_re.shape, dep_re.shape)

        loss_l2 = nn.MSELoss(reduction='sum')(int_re, img_gt.squeeze(0))
        loss_l2d = nn.MSELoss(reduction='sum')(dep_re, dep_gt.squeeze(0))
        # print(img_gt.squeeze(0).shape, dep_gt.squeeze(0).shape)

        if params.sp_ds_scale >= 1:
            loss = loss_l2d + loss_l2
        else:
            loss = loss_l2

        optimer.zero_grad()
        loss.backward()
        optimer.step()
        n_iter += 1
        if utils.is_main_process():
            logWriter.add_scalar("loss_train/all", loss, n_iter)
            logWriter.add_scalar("loss_train/l2", loss_l2, n_iter)
            logWriter.add_scalar("loss_train/l2d", loss_l2d, n_iter)

        if n_iter % len(train_loader) == 0:
        # if n_iter % 1 == 0:
            print("Sart validation...")
            with torch.no_grad():
                val_loss, logWriter = validate(model, val_loader, n_iter, val_loss, params, logWriter, logging)
                logWriter = test_on_align_cvpr(model, n_iter, logWriter, params)
                logWriter = test_on_align_fk(model, n_iter, logWriter, params)
            # save model states
            # print("Validation complete!")
            # save_checkpoint(n_iter, epoch, model, optimer,
            # file_path=params.model_dir+"/epoch_{}_{}.pth".format(epoch, n_iter))
            # print("Checkpoint saved!")

    return model, optimer, n_iter, train_loss, val_loss, logWriter
