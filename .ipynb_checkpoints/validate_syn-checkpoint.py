import os
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
from util.LFEDataset import LFEDataset
from sklearn.metrics import accuracy_score as ACC
from metric import RMSE, PSNR, SSIM, AverageMeter, MAD
from models import embedfeature
import cv2
import numpy as np
cudnn.benchmark = True
dtype = torch.cuda.FloatTensor

# 在多GPU训练后，将保存的模型参数中的键名恢复到单GPU的格式，去掉所有参数名中的 module. 前缀。
def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict

def main():
    ds_scale = 1
    model = embedfeature.EmbedFeatureModel_MUL_gray_former_mask_refine(basedim=3, in_ch=1, out_ch=1, spatial=64, tlen=256, bin_len=0.02, views=1, wall_size=2, sp_ds_scale=ds_scale)
    model_path = 'epoch_49_132741_END.pth'
    
    model.cuda()
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total Numbers of parameters are: {}".format(num_params))
    print("+++++++++++++++++++++++++++++++++++++++++++")
    
    checkpoint = torch.load(model_path, map_location="cpu")
    model_dict = model.state_dict()
    ckpt_dict = remove_module_prefix(checkpoint['state_dict'])
    
    # Check if any keys in ckpt_dict are not in model_dict
#     missing_keys = set(ckpt_dict.keys()) - set(model_dict.keys())
#     unexpected_keys = set(model_dict.keys()) - set(ckpt_dict.keys())
    
#     if missing_keys:
#         print(f"Missing keys in checkpoint: {missing_keys}")
#     if unexpected_keys:
#         print(f"Unexpected keys in model state dict: {unexpected_keys}")

    model_dict.update(ckpt_dict)
    model.load_state_dict(model_dict)
    print("Loaded and update model states!")
    print("Start eval...")

    folder_path = ['./bike']
    shineness = [0]
    val_data = LFEDataset(
        root=folder_path,
        shineness=shineness,
        for_train=False,
        ds=1,
        clip=512,
        size=256,
        scale=1,
        background=[0.05, 2],
        target_size=128,
        target_noise=0.01,
        color='gray',
        sp_ds=ds_scale,
        mask=True
    )
    
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    out_path = 'test_syn/syn_bike/'
    
    if not os.path.exists(out_path):
        os.makedirs(out_path, exist_ok=True)
        os.makedirs(os.path.join(out_path, 'int'), exist_ok=True)
        
    rmse = RMSE().cuda()
    psnr = PSNR().cuda()
    ssim = SSIM().cuda()
    mad = MAD().cuda()
    
    metric_list = ['rmse', 'psnr', 'ssim', 'acc']
    intensity_metrics = {k: AverageMeter() for k in metric_list}
    metric_list_d = ["mad", "madwomask"]
    depth_metrics = {'mad': AverageMeter(), 'madwomask': AverageMeter()}
    niter = 0
    total_time = 0
    total_samples = 0
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        model.eval()
        for sample in tqdm(val_loader):
            M_mea, raw_mea, dep_gt, img_gt = sample["ds_meas"].type(dtype), sample["raw_meas"].type(dtype), sample["dep_gt"].type(dtype), sample["img_gt"].type(dtype)
            
            starter.record()
            
            up_M_mea, re_vlo, inten_re, target, depth_re, targetd = model(M_mea, img_gt, dep_gt)
            # sig_exp, results, inten_re, target, depth_re, targetd, weight_lg, weight_f, cat_LG, F_input = model(M_mea, img_gt, dep_gt)
            
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)
            total_time += curr_time
            total_samples += M_mea.size(0)  # 累计样本数量
            
            int_re, depth_re, target, targetd = inten_re.squeeze(1), depth_re.squeeze(1), target.squeeze(1), targetd.squeeze(1)
            
            
            front_view = int_re[0, ...].cpu().numpy().transpose(1, 2, 0)
            depth_view = depth_re[0, ...].cpu().numpy().transpose(1, 2, 0)
            view_gt = target[0].cpu().numpy().transpose(1, 2, 0)
            # 图像展示的方式不同
            cv2.imwrite(os.path.join(out_path, 'int/') + f'{niter}_int.png', (front_view / np.max(front_view) * 255))
            # cv2.imwrite(os.path.join(out_path, 'dep/') + f'{niter}_dep.png', (depth_view / np.max(depth_view) * 255))

            
            foreground_gt = target.detach().cpu().numpy() * 255
            foreground_gt[foreground_gt < 10] = 0
            foreground_gt[foreground_gt > 0] = 1
            
            foreground_pred = int_re.detach().cpu().numpy() * 255
            foreground_pred[foreground_pred < 10] = 0
            foreground_pred[foreground_pred > 0] = 1
            acc_sum = 0
            for i in range(int_re.shape[0]):
                acc_sum += ACC(foreground_pred[i, 0], foreground_gt[i, 0])
            acc_sum /= int_re.shape[0]
            
            intensity_metrics['rmse'].update(rmse(int_re.clamp(0, 1), target).cpu().item())
            intensity_metrics['psnr'].update(psnr(int_re.clamp(0, 1), target).cpu().item())
            intensity_metrics['ssim'].update(ssim(int_re.clamp(0, 1), target).cpu().item())
            intensity_metrics['acc'].update(acc_sum)
            
            #depth_metrics['mad'].update(mad(depth_re.clamp(0, 1), targetd, mask=True))
            #depth_metrics['madwomask'].update(mad(depth_re.clamp(0, 1), targetd, mask=None))
            
            niter += 1
         
    log_str = ''
    for k in metric_list:
        log_str += '{:s} {:.5f} | '.format(k, intensity_metrics[k].item())
    log_str += 'depth mad {:.5f} | '.format(depth_metrics['mad'].item())    
    log_str += 'depth madwomask {:.5f} | '.format(depth_metrics['madwomask'].item())    
    print(log_str)
    
    print(f"Total Inference Time: {total_time / 1000} seconds")    #在整个数据集上的总推理时间
    average_time = (total_time / len(val_loader)) / 1000
    print(f"Average Inference Time: {average_time} seconds")       #每个样本的平均推理时间
    
    max_memory = torch.cuda.max_memory_allocated() / 1024 ** 2  # 单位为MB
    print(f"Maximum memory allocated during the run: {max_memory} MB")   #模型在推理过程中占用的最大内存
    print('Throughput: {:.2f} samples/sec'.format(total_samples / (total_time / 1000)))    #吞吐量，每秒处理的样本数量
    
if __name__ == "__main__":
    main()
