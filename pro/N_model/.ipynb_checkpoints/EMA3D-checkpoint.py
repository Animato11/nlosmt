import torch
from torch import nn
import numpy as np



#   输入为1，4，200，64，64的张量，实现了对三维数据的复杂特征变换和增强
class EMA3D(nn.Module):
    def __init__(self, channels, factor=32):
        super(EMA3D, self).__init__()
        self.groups = factor        #用于分组
        assert channels // self.groups > 0       #确保通道能被分组整除，避免出现维度不匹配
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.pool_d = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.pool_h = nn.AdaptiveAvgPool3d((1, None, 1))
        self.pool_w = nn.AdaptiveAvgPool3d((1, 1, None))    #在不同维度上独立地提取特征
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)     #在通道维度上分组进行归一化
        self.conv1x1 = nn.Conv3d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv3d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)  #处理分组后的数据

        
        
        #实现对三位数据进行复杂特征提取和融合策略
    def forward(self, x):
        b, c, d, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, d, h, w)  # b*g, c//g, d, h, w将输入张量按通道数分组
        
        #特征提取
        x_d = self.pool_d(group_x)  # b*g, c//g, d, 1, 1
        x_h = self.pool_h(group_x)  # b*g, c//g, 1, h, 1
        x_w = self.pool_w(group_x)  # b*g, c//g, 1, 1, w

        # 将这些张量扩展到原始尺寸，以便进行拼接
        x_d = x_d.expand(-1, -1, d, h, w)  # b*g, c//g, d, h, w
        x_h = x_h.expand(-1, -1, d, h, w)  # b*g, c//g, d, h, w
        x_w = x_w.expand(-1, -1, d, h, w)  # b*g, c//g, d, h, w

        # 拼接 x_d、x_h 和 x_w
        x_dhw = torch.cat([x_d, x_h, x_w], dim=2)  # b*g, c//g, 3d, h, w
        #生成新的特征图
        dhw = self.conv1x1(x_dhw)  # b*g, c//g, 3d, h, w

        # 特征拆分与加权
        x_d, x_h, x_w = torch.split(dhw, [d, d, d], dim=2)  # 分别拆分为 d, d, d

        
        #注意力机制
        x1 = self.gn(group_x * x_d.sigmoid() * x_h.sigmoid() * x_w.sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))  #注意力权重矩阵
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, dhw  对应的特征向量
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))   #注意力权重矩阵
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, dhw  对应的特征向量
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, d, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, d, h, w)