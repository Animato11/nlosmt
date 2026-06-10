import torch
import torch.nn as nn
import numpy as np
from DL_inference.network7_256.customer_layers_3 import Transient2volumn, VisibleNet, Rendering
import torch.nn.functional as F
from DL_inference.utils_pytorch.tfmodule import diffmodule as lct


###########################################################################
def normalize(data_bxcxdxhxw):
    b, c, d, h, w = data_bxcxdxhxw.shape
    data_bxcxk = data_bxcxdxhxw.reshape(b, c, -1)

    data_min = data_bxcxk.min(2, keepdim=True)[0]
    data_zmean = data_bxcxk - data_min

    # most are 0
    data_max = data_zmean.max(2, keepdim=True)[0]
    data_norm = data_zmean / (data_max + 1e-15)

    return data_norm.view(b, c, d, h, w)


################################################################
class DeepVoxels(nn.Module):

    def __init__(self,
                 nf0=16,
                 in_channels=3,
                 out_channels=3,
                 img_sidelength=256,
                 grid_dim=32,
                 bin_len=0.01,
                 wall_size=2.0,
                 mode='fk',
                 res0=0):

        super(DeepVoxels, self).__init__()

        ###################################33
        # 4 networks
        # 1 downsample
        # 2 unet
        # 3 occlusion
        # 4 render


        imsz = 128
        assert imsz == img_sidelength

        volumnsz = 64
        assert volumnsz == grid_dim
        sres = imsz // volumnsz

        tfull = 512
        tsz = 128
        volumntsz = 64
        tres = tsz // volumntsz
        # assert sres == tres

        ########################################################
        basedim = nf0
        self.basedim = basedim
        # assert not raytracing

        self.downnet = Transient2volumn(nf0=basedim, in_channels=in_channels)

        print('bin_len %.7f' % bin_len)
        self.lct = lct(spatial=imsz // sres, crop=tfull // tres, bin_len=bin_len * tres, \
                       mode=mode, wall_size=wall_size)

        layernum = 0
        self.visnet = VisibleNet(nf0=basedim * 1 + 1, layernum=layernum)

        self.depth = True
        assert out_channels == 6 or out_channels == 2
        self.rendernet = Rendering(nf0=(basedim * 1 + 1) * (layernum // 2 * 2 + 1 + 1), out_channels=out_channels // 2)
        self.depnet = Rendering(nf0=(basedim * 1 + 1) * (layernum // 2 * 2 + 1 + 1), out_channels=out_channels // 2, isdep=True)

    def todev(self, dev):
        self.lct.todev(dev, self.basedim * 1 + 1)

    def noise(self, data):
        gau = 0.05 + 0.03 * torch.randn_like(data) + data
        poi = 0.03 * torch.randn_like(data) * gau + gau
        return poi

    def forward(self, input_voxel, tbes, tens):

        if False:
            noisedata = self.noise(input_voxel)
        else:
            noisedata = input_voxel

        ###############################
        data_norm = normalize(noisedata)

        tfre = self.downnet(data_norm)

        # lct
        tfre2 = self.lct(tfre, tbes, tens)

        # resize
        x = tfre2
        zdim = x.shape[2]
        zdimnew = zdim * 100 // 128
        x = x[:, :, :zdimnew]
        tfre2 = x

        tfre2 = nn.ReLU()(tfre2)
        tfre2 = normalize(tfre2)

        ######################################
        # unet 2 voxel
        tfflat = self.visnet(tfre2)

        # render
        rendered_img = self.rendernet(tfflat)

        if self.depth:
            dep_img = self.depnet(tfflat)
            rendered_img = torch.cat([rendered_img, dep_img], dim=1)

        rendered_img = torch.clamp(rendered_img, 0, 1)
        rendered_img = rendered_img * 2 - 1
        return rendered_img


#################################################################
if __name__ == '__main__':

    basedim = 1
    tres = 2
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    frame = 512
    in_channels = 1
    data = np.zeros((1, in_channels, frame, 256, 256), dtype=np.float32)

    from scipy.io import loadmat
    data = loadmat(file_name=r'data/align_fk_256_512/bike.mat')
    rect_data_hxwxt = data['final_meas']
    M_wnoise = np.asarray(rect_data_hxwxt).astype(np.float32).reshape([1, 256, 256, -1])
    M_wnoise = M_wnoise[:, ::2, :, :] + M_wnoise[:, 1::2, :, :]
    M_wnoise = M_wnoise[:, :, ::2, :] + M_wnoise[:, :, 1::2, :]
    M_wnoise = np.ascontiguousarray(M_wnoise)
    M_wnoise = np.transpose(M_wnoise, (0, 3, 1, 2))
    # spatial sample
    ds = 1
    target_size = 128
    if False:
        raw = torch.from_numpy(M_wnoise.astype(np.float32))  # (1/3, t, h, w)
        mask = torch.zeros_like(raw)  # 1 t h w
        for index_i in range(ds // 2, 128, ds):
            for index_j in range(ds // 2, 128, ds):
                mask[:, :, index_i, index_j] = 1
        M_mea = raw * mask
        M_mea = M_mea.unsqueeze(0)
    else:
        M_wnoise = M_wnoise[:, :, ds // 2::ds, ds // 2::ds]
        M_mea = torch.from_numpy(M_wnoise[None])
        # no change 512 data
        b, c, t, h, w = M_mea.shape
        M_mea = M_mea.reshape(-1, t, h, w)
        M_mea = F.interpolate(M_mea, size=(128, 128), mode='nearest')
        M_mea = M_mea.reshape(b, c, t, target_size, target_size)
    tfdata = M_mea.to(dev)

    model = DeepVoxels(
        nf0=basedim,
        in_channels=in_channels,
        out_channels=2,
        img_sidelength=128,
        grid_dim=64,
        mode='fk')
    model = model.to(dev)
    # model.todev(dev)
    tbe = 0
    tlen = 256
    re = model(tfdata, [tbe, tbe, tbe], [tbe + tlen, tbe + tlen, tbe + tlen])
    print('\n')
    print(re.shape)
    print('\n')

    re = re.detach().cpu().numpy()
    re = (re + 1) / 2
    im = re[0, 0] # (128,128),
    dep = re[0, 1]
    im = im / np.max(im)

    import cv2
    cv2.imshow('im', im)
    cv2.imshow('dep', dep)
    cv2.waitKey()


