import os
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import scipy.io as scio

from network7_256.deepvoxel import DeepVoxels
import torch.nn.functional as F
cudnn.benchmark = True
dtype = torch.cuda.FloatTensor
lsmx = torch.nn.LogSoftmax(dim=1)
smx = torch.nn.Softmax(dim=1)
import cv2


def main():
    # baseline
    ds = 1
    spatial = 128 // ds
    model = DeepVoxels(
        nf0=1,
        in_channels=1,
        out_channels=2,
        img_sidelength=128,
        grid_dim=64,
        mode='fk')

    model_path = 'outputLFE_ds1_2024_1017/epoch_49_132741_END.pth'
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
    print("Start eval...")
    rw_path = 'data/cvpr2023_data'
    out_path = 'test_cvpr'
    if not os.path.exists(out_path):
        os.makedirs(out_path, exist_ok=True)
    all_file = []
    files = os.listdir(rw_path)
    for fi in files:
        fi_d = os.path.join(rw_path, fi)
        all_file.append(fi_d)
    for i in range(len(all_file)):

        transient_data = scio.loadmat(all_file[i])
        transient_data = transient_data['data']
        transient_data = transient_data.transpose([1, 0, 2])

        h, w, t = transient_data.shape
        if h == 256:
            transient_data = transient_data[0::2, :, :] + transient_data[1::2, :, :]
            transient_data = transient_data[:, 0::2, :] + transient_data[:, 1::2, :]
        else:
            pass

        M_wnoise = np.asarray(transient_data).astype(np.float32).reshape([1, 128, 128, -1])
        M_wnoise = np.ascontiguousarray(M_wnoise)
        M_wnoise = np.transpose(M_wnoise, (0, 3, 1, 2))

        if False:
            raw = torch.from_numpy(M_wnoise.astype(np.float32))
            mask = torch.zeros_like(raw)  # 1 t h w
            for index_i in range(ds // 2, 128, ds):
                for index_j in range(ds // 2, 128, ds):
                    mask[:, :, index_i, index_j] = 1
            M_mea = raw * mask
            M_mea = M_mea.unsqueeze(0)
        else:
            M_wnoise = M_wnoise[:, :, ds // 2::ds, ds // 2::ds]
            M_mea = torch.from_numpy(M_wnoise[None])
            M_mea = F.interpolate(M_mea, [512, 128, 128])

        print(M_mea.shape)
        with torch.no_grad():
            model.eval()
            M_mea = M_mea.cuda()
            tbe = 0
            tlen = 256
            inten_re = model(M_mea, [tbe, tbe, tbe], [tbe + tlen, tbe + tlen, tbe + tlen])
            inten_re = (inten_re + 1) / 2
            int_re = inten_re[0, 0]
            im_re = int_re.unsqueeze(0).unsqueeze(0)
            front_view = im_re.detach().cpu().numpy()[0, 0]
            cv2.imwrite(out_path + files[i][:-4] + f'{spatial}to128.png', (front_view / np.max(front_view)) * 255)


if __name__ == "__main__":
    main()
