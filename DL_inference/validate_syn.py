import os
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler, RandomSampler
from tqdm import tqdm

from network7_256.deepvoxel import DeepVoxels
from utils_pytorch.LFEDataset import LFEDataset
from sklearn.metrics import accuracy_score as ACC
from utils_pytorch.metric import RMSE, PSNR, SSIM, AverageMeter, MAD
from utils_pytorch.tools import *

cudnn.benchmark = True
dtype = torch.cuda.FloatTensor
lsmx = torch.nn.LogSoftmax(dim=1)
smx = torch.nn.Softmax(dim=1)


def main():
    ds_scale = 1
    model = DeepVoxels(
        nf0=1,
        in_channels=1,
        out_channels=2,
        img_sidelength=128,
        grid_dim=64,
        mode='fk')
    model_path = 'epoch_49_132741_END.pth'

    model.cuda()
    # model = torch.nn.DataParallel(model)
    # print(model)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total Numbers of parameters are: {}".format(num_params))
    print("+++++++++++++++++++++++++++++++++++++++++++")

    checkpoint = torch.load(model_path, map_location="cpu")
    model_dict = model.state_dict()
    ckpt_dict = checkpoint['state_dict']
    model_dict.update(ckpt_dict)
    # for k in ckpt_dict.keys():
    #    model_dict.update({k[7:]: ckpt_dict[k]})
    model.load_state_dict(model_dict)
    print("Loaded and update model states!")
    print("Start eval...")

    folder_path = ['bike']
    shineness = [0]
    val_data = LFEDataset(root=folder_path,  # dataset root directory
                          shineness=shineness,
                          for_train=False,
                          ds=1,  # temporal down-sampling factor
                          clip=512,  # time range of histograms
                          size=256,  # measurement size (unit: px)
                          scale=1,  # scaling factor (float or float tuple)
                          background=[0.05, 2],  # background noise rate (float or float tuple)
                          target_size=128,  # target image size (unit: px)
                          target_noise=0.01,  # standard deviation of target image noise
                          color='gray',  # color channel(s) of target image
                          sp_ds=ds_scale,  # spatial resolution downsample
                          mask=False)  # mea * mask or not

    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    out_path = 'test_syn/'

    if not os.path.exists(out_path):
        os.makedirs(out_path, exist_ok=True)
        os.makedirs(os.path.join(out_path, 'int'), exist_ok=True)
        # os.makedirs(os.path.join(out_path,'dep'), exist_ok=True)

    rmse = RMSE().cuda()
    psnr = PSNR().cuda()
    ssim = SSIM().cuda()
    mad = MAD().cuda()

    metric_list = ['rmse', 'psnr', 'ssim', 'acc']
    intensity_metrics = {k: AverageMeter() for k in metric_list}
    depth_metrics = {'mad': AverageMeter(), 'madwomask': AverageMeter()}
    niter = 0
    total_time = 0
    total_samples = 0
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        model.eval()
        for sample in tqdm(val_loader):
            # if niter==10:break;
            M_mea, raw_mea, dep_gt, img_gt = sample["ds_meas"].type(dtype), sample["raw_meas"].type(dtype), sample[
                "dep_gt"].type(dtype), sample["img_gt"].type(dtype)
            # print(M_mea.shape, raw_mea.shape)
            ###### predict ######
            starter.record()
            tbe = 0
            tlen = 256
            inten_re= model(M_mea, [tbe, tbe, tbe], [tbe + tlen, tbe + tlen, tbe + tlen])
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)  # 计算时间
            total_time += curr_time
            total_samples += M_mea.size(0)  # 累计样本数量
            
            target = img_gt.squeeze(0)
            inten_re = (inten_re + 1) / 2
            int_re = inten_re[0, 0].unsqueeze(0).unsqueeze(0)
            dep_re = inten_re[0, 1].unsqueeze(0).unsqueeze(0)
            # int("dep_re:", dep_re.shape) 1 1 128 128
            # target, targetd = target.squeeze(1), targetd.squeeze(1)
            # rget= target.squeeze(1)
            # print("Target shape:", target.shape)  1 128 128
            front_view = int_re[0, ...].cpu().numpy().transpose(1, 2, 0) 
            # print("front_view shape:", front_view.shape) 128 128 1
            depth_view = dep_re[0, ...].cpu().numpy().transpose(1, 2, 0)
            # print("depth_view:", depth_view.shape)  128 128 1
            view_gt = target[0, ...].cpu().numpy().transpose(1, 2, 0)
            cv2.imwrite(os.path.join(out_path, 'int/') + f'{niter}_int.png', (front_view / np.max(front_view) * 255))
            # cv2.imwrite(os.path.join(out_path,'dep/') + f'{niter}_dep.png', (depth_view/np.max(depth_view)*255))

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
