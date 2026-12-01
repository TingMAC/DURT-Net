import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19
from .module_util import *
import functools
try:
    from models.modules.DCNv2.dcn_v2 import DCN_sep
except ImportError:
    raise ImportError('Failed to import DCNv2 module.')

class TextureWarpingModule(nn.Module):

    def __init__(self, channel, cond_channels, deformable_groups, previous_offset_channel=0):
        super(TextureWarpingModule, self).__init__()
        self.offset_conv1 = nn.Sequential(
            nn.Conv2d(channel + cond_channels, channel, kernel_size=1),
            nn.GroupNorm(num_groups=channel, num_channels=channel, eps=1e-6, affine=True), nn.SiLU(inplace=True),
            nn.Conv2d(channel, channel, groups=channel, kernel_size=7, padding=3),
            nn.GroupNorm(num_groups=channel, num_channels=channel, eps=1e-6, affine=True), nn.SiLU(inplace=True),
            nn.Conv2d(channel, channel, kernel_size=1))

        self.offset_conv2 = nn.Sequential(
            nn.Conv2d(channel + previous_offset_channel, channel, 3, 1, 1),
            nn.GroupNorm(num_groups=channel, num_channels=channel, eps=1e-6, affine=True), nn.SiLU(inplace=True))  
        
        self.dcnpack = DCN_sep(channel, channel, 3, stride=1, padding=1, dilation=1,
                            deformable_groups=deformable_groups)
    def forward(self, x_main, inpfeat, previous_offset=None):
        _, _, h, w = inpfeat.shape
        offset = self.offset_conv1(torch.cat([inpfeat, x_main], dim=1))
        if previous_offset is None:
            offset = self.offset_conv2(offset)
        else:
            offset = self.offset_conv2(torch.cat([offset, previous_offset], dim=1))
        warp_feat = self.dcnpack(x_main, offset)
        return warp_feat

def calc_mean_std(features):
    """

    :param features: shape of features -> [batch_size, c, h, w]
    :return: features_mean, feature_s: shape of mean/std ->[batch_size, c, 1, 1]
    """

    batch_size, c = features.size()[:2]
    features_mean = features.reshape(batch_size, c, -1).mean(dim=2).reshape(batch_size, c, 1, 1)
    features_std = features.reshape(batch_size, c, -1).std(dim=2).reshape(batch_size, c, 1, 1) + 1e-6
    return features_mean, features_std


def adain(content_features, style_features):
    """
    Adaptive Instance Normalization

    :param content_features: shape -> [batch_size, c, h, w]
    :param style_features: shape -> [batch_size, c, h, w]
    :return: normalized_features shape -> [batch_size, c, h, w]
    """
    content_mean, content_std = calc_mean_std(content_features)
    style_mean, style_std = calc_mean_std(style_features)
    normalized_features = style_std * (content_features - content_mean) / content_std + style_mean
    return normalized_features

class VGGEncoder1(nn.Module): # 3 levels
    def __init__(self,in_channel=24):
        super().__init__()
        # 加载预训练的 VGG19
        vgg = vgg19(pretrained=True).features
        
        # 替换第一层卷积，使其输入通道数为 24
        first_conv = nn.Conv2d(in_channel, 64, kernel_size=3, padding=1)
        
        # 初始化新卷积层的权重（可以随机初始化，或者部分复制预训练权重）
        # 这里我们随机初始化新卷积层的权重
        nn.init.kaiming_normal_(first_conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(first_conv.bias)
        
        # 替换 VGG19 的第一层卷积
        vgg[0] = first_conv
        
        # 切片 VGG19 的特征提取部分
        self.slice1 = vgg[: 2]  # 第一层卷积 + ReLU
        self.slice2 = vgg[2: 7]  # 第二层卷积 + ReLU + MaxPool
        self.slice3 = vgg[7: 12]  # 第三层卷积 + ReLU + MaxPool
        # self.slice4 = vgg[12: 21]  # 第四层卷积 + ReLU + MaxPool
        
        # 冻结参数
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, images, output_last_feature=False):
        h1 = self.slice1(images)  # [batch_size, 64, H, W]
        h2 = self.slice2(h1)      # [batch_size, 128, H/2, W/2]
        h3 = self.slice3(h2)      # [batch_size, 256, H/4, W/4]
        # h4 = self.slice4(h3)      # [batch_size, 512, H/8, W/8]
        
        if output_last_feature:
            return h3
        else:
            return h1, h2, h3


class VGGEncoder2(nn.Module): # For DIN
    def __init__(self,in_channel=24):
        super().__init__()
        # 加载预训练的 VGG19
        vgg = vgg19(pretrained=True).features
        
        # 替换第一层卷积，使其输入通道数为 24
        first_conv = nn.Conv2d(in_channel, 64, kernel_size=3, padding=1)
        
        # 初始化新卷积层的权重（可以随机初始化，或者部分复制预训练权重）
        # 这里我们随机初始化新卷积层的权重
        nn.init.kaiming_normal_(first_conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(first_conv.bias)
        
        # 替换 VGG19 的第一层卷积
        vgg[0] = first_conv
        
        # 切片 VGG19 的特征提取部分
        self.slice1 = vgg[: 2]  # 第一层卷积 + ReLU
        self.slice2 = vgg[2: 7]  # 第二层卷积 + ReLU + MaxPool
        self.slice3 = vgg[7: 12]  # 第三层卷积 + ReLU + MaxPool
        # self.slice4 = vgg[12: 21]  # 第四层卷积 + ReLU + MaxPool
        
        # 冻结参数
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, images, output_last_feature=False):
        h1 = self.slice1(images)  # [batch_size, 64, H, W]
        h2 = self.slice2(h1)      # [batch_size, 128, H/2, W/2]
        h3 = self.slice3(h2)      # [batch_size, 256, H/4, W/4]
        # h4 = self.slice4(h3)      # [batch_size, 512, H/8, W/8]
        
        if output_last_feature:
            return h3
        else:
            return h1, h2, h3


class LiteEncoder1(nn.Module):
    def __init__(self, in_channels=24):
        super().__init__()
        
        # Stage 1: conv → relu
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Stage 2: conv + downsample
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)  # downsample to H/2
        )

        # Stage 3: conv + downsample
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)  # downsample to H/4
        )

    def forward(self, x, output_last_feature=False):
        h1 = self.enc1(x)   # [B, 64, H, W]
        h2 = self.enc2(h1)  # [B, 128, H/2, W/2]
        h3 = self.enc3(h2)  # [B, 256, H/4, W/4]

        if output_last_feature:
            return h3
        else:
            return h1, h2, h3

class RC(nn.Module):
    """A wrapper of ReflectionPad2d and Conv2d"""
    def __init__(self, in_channels, out_channels, kernel_size=3, pad_size=1, activated=True):
        super().__init__()
        self.pad = nn.ReflectionPad2d((pad_size, pad_size, pad_size, pad_size))
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.activated = activated

    def forward(self, x):
        h = self.pad(x)
        h = self.conv(h)
        if self.activated:
            return F.relu(h)
        else:
            return h


class Decoder2(nn.Module):
    def __init__(self, in_channels=24):
        super().__init__()
        # self.conv1 = nn.Conv2d(in_channels=512, out_channels=256, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=256, out_channels=128, kernel_size=1, stride=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=64, kernel_size=1, stride=1, padding=0)

        # self.rc1 = RC(512, 256, 3, 1)
        # self.rc2 = RC(256, 256, 3, 1)

        # self.rc3 = RC(256, 256, 3, 1)
        # self.rc4 = RC(256, 256, 3, 1)

        self.rc5 = RC(256, 128, 3, 1)
        self.rc6 = RC(128, 128, 3, 1)
        
        self.rc7 = RC(128, 64, 3, 1)
        self.rc8 = RC(64, 64, 3, 1)
        self.rc9 = RC(64, in_channels, 3, 1, False)

    def forward(self, f1, f2, f3):

        # h = self.rc1(f4) # [batch_size, 256, H/8, W/8]
        # h = F.interpolate(h, scale_factor=2) # [batch_size, 256, H/4, W/4]
        # h = self.conv1(torch.cat([h,f3],dim=1))
        # h = self.rc2(h)  # [batch_size, 256, H/4, W/4]
        # h = self.rc3(h)  # [batch_size, 256, H/4, W/4]
        # h = self.rc4(h)  # [batch_size, 256, H/4, W/4]
        h = self.rc5(f3)  # [batch_size, 128, H/4, W/4]
        h = F.interpolate(h, scale_factor=2) # [batch_size, 128, H/2, W/2]
        h = self.conv2(torch.cat([h,f2],dim=1))
        h = self.rc6(h)  # [batch_size, 128, H/2, W/2]
        h = self.rc7(h)  # [batch_size, 64, H/2, W/2]
        h = F.interpolate(h, scale_factor=2) # [batch_size, 64, H, W]
        h = self.conv3(torch.cat([h,f1],dim=1))
        h = self.rc8(h) # [batch_size, 64, H, W]
        h = self.rc9(h) # [batch_size, 24, H, W]
        return h

class Decoder1(nn.Module):
    def __init__(self, in_channels=24):
        super().__init__()
        # self.conv1 = nn.Conv2d(in_channels=512, out_channels=256, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=256, out_channels=128, kernel_size=1, stride=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=64, kernel_size=1, stride=1, padding=0)

        # self.rc1 = RC(512, 256, 3, 1)
        # self.rc2 = RC(256, 256, 3, 1)

        # self.rc3 = RC(256, 256, 3, 1)
        # self.rc4 = RC(256, 256, 3, 1)

        self.rc5 = RC(256, 128, 3, 1)
        self.rc6 = RC(128, 128, 3, 1)
        
        self.rc7 = RC(128, 64, 3, 1)
        self.rc8 = RC(64, 64, 3, 1)
        self.rc9 = RC(64, in_channels, 3, 1, False)

    def forward(self, f1, f2, f3):

        # h = self.rc1(f4) # [batch_size, 256, H/8, W/8]
        # h = F.interpolate(h, scale_factor=2) # [batch_size, 256, H/4, W/4]
        # h = self.conv1(torch.cat([h,f3],dim=1))
        # h = self.rc2(h)  # [batch_size, 256, H/4, W/4]
        # h = self.rc3(h)  # [batch_size, 256, H/4, W/4]
        # h = self.rc4(h)  # [batch_size, 256, H/4, W/4]
        h = self.rc5(f3)  # [batch_size, 128, H/4, W/4]
        h = F.interpolate(h, scale_factor=2) # [batch_size, 128, H/2, W/2]
        h = self.conv2(torch.cat([h,f2],dim=1))
        h = self.rc6(h)  # [batch_size, 128, H/2, W/2]
        h = self.rc7(h)  # [batch_size, 64, H/2, W/2]
        h = F.interpolate(h, scale_factor=2) # [batch_size, 64, H, W]
        h = self.conv3(torch.cat([h,f1],dim=1))
        h = self.rc8(h) # [batch_size, 64, H, W]
        h = self.rc9(h) # [batch_size, 24, H, W]
        return h


# class ProxNet(nn.Module):
#     def __init__(self, channel_fea):
#         super(ProxNet, self).__init__()
#         self.channel_fea = channel_fea
#         self.conv1x1 = nn.Conv2d(in_channels=self.channel_fea*3, out_channels=self.channel_fea, kernel_size=1, stride=1, padding=0)
#         basic_block = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
#         self.prox = make_layer(basic_block, 12)


#     def forward(self, x, memo_x1,memo_x2):

#         x = self.conv1x1(torch.cat([x,memo_x1,memo_x2],dim=1))
#         features = []
#         for i, layer in enumerate(self.prox):
#             x = layer(x)
#             features.append(x)
#         t = features[10]
#         return x,t

class ProxNet(nn.Module):
    def __init__(self, channel_fea):
        super(ProxNet, self).__init__()
        self.channel_fea = channel_fea
        basic_block = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        self.prox = make_layer(basic_block, 12)

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.prox):
            x = layer(x)
            features.append(x)
        t = features[10]
        return x,t
    
class ProxNet_Memo(nn.Module):
    def __init__(self, channel_fea):
        super(ProxNet_Memo, self).__init__()
        self.channel_fea = channel_fea
        basic_block = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        self.prox = make_layer(basic_block, 12)

        self.memoFusion = GateFuse3(in_channels=self.channel_fea, fusion_type='add')

    def forward(self, x, memo1=None, memo2=None):
        features = []
        for i, layer in enumerate(self.prox):
            if i == 1 and memo1 != None:
                x = self.memoFusion(x,memo1,memo2)
            x = layer(x)
            features.append(x)
        t = features[10]

        return x,t

    
class ProxC_Memo(nn.Module):
    def __init__(self, channel_fea):
        super(ProxC_Memo, self).__init__()
        self.channel_fea = channel_fea
        self.conv1x1 = nn.Conv2d(in_channels=self.channel_fea*2, out_channels=self.channel_fea, kernel_size=1, stride=1, padding=0)
        basic_block = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        self.prox = make_layer(basic_block, 12)

    def forward(self, x, memo=None):
        features = []
        for i, layer in enumerate(self.prox):
            if i == 1 and memo != None:
                x = layer(self.conv1x1(torch.cat([x,memo],dim=1)))
            else:
                x = layer(x)
            features.append(x)
        t = features[10]

        return x,t


class AdaINModule(nn.Module):
    def __init__(self,in_channels, out_channels, alpha=1.0, lam=10):
        super(AdaINModule,self).__init__()
        self.encoder = VGGEncoder1(in_channel = in_channels)
        # self.encoder = Encoder1(in_channels = in_channels)
        # self.encoder= LiteEncoder1(in_channels = in_channels)
        self.decoder = Decoder1(in_channels = in_channels)
        self.align1 = TextureWarpingModule(channel = 64, cond_channels = 64, deformable_groups = 4)
        self.align2 = TextureWarpingModule(channel = 128, cond_channels = 128, deformable_groups = 4)
        self.align3 = TextureWarpingModule(channel = 256, cond_channels = 256, deformable_groups = 4)
        # self.align4 = TextureWarpingModule(channel = 512, cond_channels = 512, deformable_groups = 4)
        self.alpha = alpha
        self.lam = lam

        # print('----------------------------params--------------------------')

        # En1_params = sum(p.numel() for p in self.encoder.parameters())
        # print(f"En1_params parameters: {En1_params}")
        # En2_params = sum(p.numel() for p in self.encoder_2.parameters())
        # print(f"En2_params parameters: {En2_params}")
        # En3_params= sum(p.numel() for p in self.encoder3.parameters())
        # print(f"En3_params parameters: {En3_params}")

    @staticmethod
    def calc_content_loss(out_features, t):
        return F.mse_loss(out_features, t)

    @staticmethod
    def calc_style_loss(content_middle_features, style_middle_features):
        loss = 0
        for c, s in zip(content_middle_features, style_middle_features):
            c_mean, c_std = calc_mean_std(c)
            s_mean, s_std = calc_mean_std(s)
            loss += F.mse_loss(c_mean, s_mean) + F.mse_loss(c_std, s_std)
        return loss

    def forward(self, content_images, style_images):
        content_h1, content_h2, content_h3 = self.encoder(content_images, output_last_feature=False)
        style_h1, style_h2, style_h3 = self.encoder(style_images, output_last_feature=False)
        t1 = adain(content_h1, style_h1)
        t1 = self.alpha * t1 + (1 - self.alpha) * content_h1
        t1 = self.align1(t1,style_h1)

        t2 = adain(content_h2, style_h2)
        t2 = self.alpha * t2 + (1 - self.alpha) * content_h2
        t2 = self.align2(t2,style_h2)

        t3 = adain(content_h3, style_h3)
        t3 = self.alpha * t3 + (1 - self.alpha) * content_h3
        t3 = self.align3(t3,style_h3)

        # t4 = adain(content_h4, style_h4)
        # t4 = self.alpha * t4 + (1 - self.alpha) * content_h4
        # t4 = self.align4(content_h4,style_h4)

        out = self.decoder(t1, t2, t3)
        return out


def roll(x, shift, dim):
    """
    Similar to np.roll but applies to PyTorch Tensors.
    Args:
        x (torch.Tensor): A PyTorch tensor.
        shift (int): Amount to roll.
        dim (int): Which dimension to roll.
    Returns:
        torch.Tensor: Rolled version of x.
    """
    if isinstance(shift, (tuple, list)):
        assert len(shift) == len(dim)
        for s, d in zip(shift, dim):
            x = roll(x, s, d)
        return x
    shift = shift % x.size(dim)
    if shift == 0:
        return x
    left = x.narrow(dim, 0, x.size(dim) - shift)
    right = x.narrow(dim, x.size(dim) - shift, shift)
    return torch.cat((right, left), dim=dim)

 
def fftshift(x, dim=(-2,-1)):
    """
    Similar to np.fft.fftshift but applies to PyTorch Tensors
    Args:
        x (torch.Tensor): A PyTorch tensor.
        dim (int): Which dimension to fftshift.
    Returns:
        torch.Tensor: fftshifted version of x.
    """
    if dim is None:
        dim = tuple(range(x.dim()))
        shift = [dim // 2 for dim in x.shape]
    elif isinstance(dim, int):
        shift = x.shape[dim] // 2
    else:
        shift = [x.shape[i] // 2 for i in dim]

    return roll(x, shift, dim)


def real_to_complex(img):
    if len(img.shape)==3:
        data = img.unsqueeze(0)
    else:
        data = img
    y = torch.fft.fftn(data, dim=(-2,-1))
    y = fftshift(y, dim=(-2,-1))  ## (1,1,h,w)
    y_complex = torch.cat([y.real, y.imag], 1)  ## (1,2,h,w)
    if len(img.shape)==3:
        y_complex = y_complex[0]
    return y_complex

def complex_to_real(data):
    if len(data.shape)==3:
        data1 = data.unsqueeze(0)
    else:
        data1 = data
    h, w = data.shape[-2], data.shape[-1]
    y_real, y_imag = torch.chunk(data1, 2, dim=1)
    y = torch.complex(y_real, y_imag)
    y = fftshift(y, dim=(-2,-1))  ## (1,1,h,w)
    y = torch.fft.ifftn(y,s=(h,w),dim=(-2,-1)).abs()
    if len(data.shape)==3:
        y = y[0]
    return y

class SEGate(nn.Module):
    """Squeeze-and-Excitation风格的门控模块"""
    def __init__(self, in_channels, reduction=8, bias=False):
        super(SEGate, self).__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, 1, 1, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.gate(x)
    
class GateFuse3(nn.Module):
    def __init__(self, in_channels, fusion_type='add', out_channels=None, bias=False):
        """
        Args:
            in_channels (int): 输入通道数（x1, x2, x3 通道数必须一样）
            fusion_type (str): 'add'（加权求和）或 'concat'（拼接后卷积）
            out_channels (int or None): 拼接模式下输出通道数（若是'add'模式可以忽略）
            bias (bool): 卷积层是否加 bias
        """
        super(GateFuse3, self).__init__()
        self.fusion_type = fusion_type

        # 初始化 Gate
        self.gate1 = SEGate(in_channels)
        self.gate2 = SEGate(in_channels)
        self.gate3 = SEGate(in_channels)

        # 归一化
        # self.norm1 = nn.BatchNorm2d(in_channels)
        # self.norm2 = nn.BatchNorm2d(in_channels)
        # self.norm3 = nn.BatchNorm2d(in_channels)

        if fusion_type == 'concat':
            assert out_channels is not None, "out_channels must be specified when fusion_type is 'concat'"
            self.fuse_conv = nn.Conv2d(in_channels * 3, out_channels, kernel_size=1, bias=bias)

    def forward(self, x1, x2, x3):

        # 1. 生成门控权重
        g1 = self.gate1(x1)
        g2 = self.gate2(x2)
        g3 = self.gate3(x3)

        # 2. 加权原始特征
        x1_weighted = g1 * x1
        x2_weighted = g2 * x2
        x3_weighted = g3 * x3

        # 3. 融合策略
        if self.fusion_type == 'add':
            out = x1_weighted + x2_weighted + x3_weighted
        elif self.fusion_type == 'concat':
            out = torch.cat([x1_weighted, x2_weighted, x3_weighted], dim=1)  # 通道方向拼接
            out = self.fuse_conv(out)
        else:
            raise ValueError(f"Unsupported fusion type: {self.fusion_type}")

        return out
    
class GateFuse2(nn.Module):
    def __init__(self, in_channels, fusion_type='add', out_channels=None, bias=False):
        """
        Args:
            in_channels (int): 输入通道数（x1, x2通道数必须一样）
            fusion_type (str): 'add'（加权求和）或 'concat'（拼接后卷积）
            out_channels (int or None): 拼接模式下输出通道数（若是'add'模式可以忽略）
            bias (bool): 卷积层是否加 bias
        """
        super(GateFuse2, self).__init__()
        self.fusion_type = fusion_type

        # 初始化 Gate
        self.gate1 = SEGate(in_channels)
        self.gate2 = SEGate(in_channels)


        if fusion_type == 'concat':
            assert out_channels is not None, "out_channels must be specified when fusion_type is 'concat'"
            self.fuse_conv = nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=bias)

    def forward(self, x1, x2):

        # 1. 生成门控权重
        g1 = self.gate1(x1)
        g2 = self.gate2(x2)

        # 2. 加权原始特征
        x1_weighted = g1 * x1
        x2_weighted = g2 * x2

        # 3. 融合策略
        if self.fusion_type == 'add':
            out = x1_weighted + x2_weighted 
        elif self.fusion_type == 'concat':
            out = torch.cat([x1_weighted, x2_weighted], dim=1)  # 通道方向拼接
            out = self.fuse_conv(out)
        else:
            raise ValueError(f"Unsupported fusion type: {self.fusion_type}")

        return out
    

class MR_INA(nn.Module):
    def __init__(self, opt):
        super(MR_INA, self).__init__()

        self.image_channel = opt['c_image']  
        self.channel_in = opt['nf']   # c_i, default=32
        self.channel_fea = opt['nf']  # c_f, default=32
        self.iter_num = opt['stages']   # iteration stages T, default=4
        self.num_scales = opt.get('num_scales', 3)  # 多尺度数量，默认为3
        self.weight_adaIN = opt['weight_adaIN']  # weight for AdaIN loss, default=10
        self.k = opt['k']
        # 变量初始化
        basic_block1 = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        self.init_x = make_layer(basic_block1, 10)
        
        basic_block2 = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        self.map_y = make_layer(basic_block2, 10)

        # 多尺度特征提取器替代原来的A变换
        # self.multiscale_extractor = MultiScaleFeatureExtractor(
        #     channel_in=self.channel_in, 
        #     channel_fea=self.channel_fea,
        #     num_scales=self.num_scales
        # )

        ## DAS模块用于空间变换
        self.adaIN = AdaINModule(in_channels=self.channel_in, out_channels=self.channel_in,alpha=self.weight_adaIN, lam=10)
        # self.DIN = DINModule(in_channels=self.channel_in, out_channels=self.channel_in,alpha=self.weight_adaIN, lam=10)
        basic_block3 = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        self.extract_y = make_layer(basic_block3, 10)

        self.D=nn.Conv2d(in_channels=self.k, out_channels=self.channel_in , kernel_size=9,stride=1, padding=4, bias=False)
        self.DT=nn.ConvTranspose2d(self.channel_in, self.k, kernel_size=9, stride=1, padding=4)
        self.H=nn.Conv2d(in_channels=self.k, out_channels=self.channel_in , kernel_size=9,stride=1, padding=4, bias=False)
        self.HT=nn.ConvTranspose2d(self.channel_in, self.k, kernel_size=9, stride=1, padding=4)


        ## 卷积层用于特征变换
        # 将x映射到特征域
        self.trans_G = nn.Sequential(*[nn.Conv2d(in_channels=self.channel_in, out_channels=self.channel_fea, kernel_size=3, padding=3 // 2), \
                                    nn.ReLU(), \
                                   nn.Conv2d(in_channels=self.channel_fea, out_channels=self.channel_fea, kernel_size=3, padding=3 // 2), \
                                   nn.ReLU(), \
                                   nn.Conv2d(in_channels=self.channel_fea, out_channels=self.channel_fea, kernel_size=3, padding=3 // 2)])
        # 将x特征映射回图像域
        self.trans_GD = nn.Sequential(*[nn.Conv2d(in_channels=self.channel_fea, out_channels=self.channel_fea, kernel_size=3, padding=3 // 2), \
                                    nn.ReLU(), \
                                   nn.Conv2d(in_channels=self.channel_fea, out_channels=self.channel_fea, kernel_size=3, padding=3 // 2), \
                                   nn.ReLU(), \
                                   nn.Conv2d(in_channels=self.channel_fea, out_channels=self.channel_in, kernel_size=3, padding=3 // 2)])

        #inner-cross memory
        # self.M2ANetX_1 = M2ANetX(channels=self.channel_fea)
        # self.M2ANetX_2 = M2ANetX(channels=self.channel_fea)
        # self.memoAug_1 = EEM(f=32, C1=16, C2=16, num_heads=4, bias=4)
        # # self.memoAug_2 = EEM(f=32, C1=16, C2=16, num_heads=4, bias=4)
        # self.memoGate_1 = GateFuse2(in_channels=self.channel_fea, fusion_type='add')
        # self.memoGate_2 = GateFuse2(in_channels=self.channel_fea, fusion_type='add')

        # self.memoGate_1 = GateFuse(in_channels=self.channel_fea,fusion_type='concat', out_channels=self.channel_fea)
        # self.memoGate_2 = GateFuse(in_channels=self.channel_fea,fusion_type='concat', out_channels=self.channel_fea)

        # total_params = sum(p.numel() for p in self.memoGate_1.parameters())
        # print(f"memoGate_1 parameters: {total_params}")
        # total_params = sum(p.numel() for p in self.memoGate_2.parameters())
        # print(f"memoGate_1 parameters: {total_params}")

        ## 近端网络
        # self.prox_x1 = UNet_DD32_attention(Ch = self.channel_in, nc = self.channel_fea)
        self.prox_x1 = ProxNet_Memo(self.channel_fea)

        # basic_block_x2 = functools.partial(ResidualBlock_noBN, nf=self.channel_fea)
        # self.prox_x2 = make_layer(basic_block_x2, 12)
        self.prox_C = ProxC_Memo(self.k)
        self.prox_x2 = ProxNet_Memo(self.channel_fea)
        # self.prox_x2 = UNet_DD32_attention(Ch = self.channel_in, nc = self.channel_fea)

        ## 超参数
        self.mu_x2 = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(self.iter_num)])
        self.mu_x1 = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(self.iter_num)])
        # self.alpha = [nn.Parameter(torch.tensor(1.0)) for _ in range(self.iter_num)]
        self.beta = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(self.iter_num)])
        # self.lambda_reg = [nn.Parameter(torch.tensor(1.0)) for _ in range(self.iter_num)]  # 正则化参数λ
        self.mu_C = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(self.iter_num)])

        ## 加权平均层 (WAL): 将C_i图像映射到单个图像
        self.WAL = nn.Conv2d(in_channels=self.channel_in, out_channels=self.image_channel, kernel_size=3, padding=3 // 2)
        
    def data_consistency_layer(self, generated, X_k, mask):
        gene_complex = real_to_complex(generated)
        output_complex = X_k + gene_complex * (1.0 - mask)
        output_img = complex_to_real(output_complex)
        return output_img
    
    def forward(self, x, y, mask):
        # x: 目标图像 (b,1,h,w)
        # y: 全采样参考图像 (b,1,h,w)
        # mask: 预定义掩码 (1,2,h,w)

        # CE
        mask_single = mask
        x_k_single = real_to_complex(x)
        x = x.repeat(1,self.channel_in,1,1)
        y = y.repeat(1,self.channel_in,1,1)

        mask = mask.repeat(1,self.channel_in,1,1)
        x_under = x
        x_k_under = real_to_complex(x_under)
        
        # 初始化变量
        x_t0 = x
        
        # 提取参考图像特征
        y = self.map_y(y)


        # 初始化记忆变量
        C = torch.zeros(x_t0.shape[0], self.k, x_t0.shape[2], x_t0.shape[3]).cuda()
        c_memo= C

        for i in range(self.iter_num):
            
            # DC层
            if i == 0:  # 图像 -> 特征
                x_t0 = self.init_x(x_under)
            else:  # 特征 -> 图像
                x_image = self.trans_GD(x_t0)
                DC_x = self.data_consistency_layer(x_image, x_k_under, mask)
                x_t0 = self.trans_G(DC_x)

            # 第一步优化: 数据一致性
            refine1 = x_t0 - self.mu_x1[i]*self.beta[i]*(complex_to_real(real_to_complex(x_t0)-x_k_under))
            # memo1
            if i != 0: 
                xt_1, t1 = self.prox_x1(refine1,t1,t2) 
            else:
                xt_1, t1 = self.prox_x1(refine1) 

            # 对齐参考图像
            t_y = self.adaIN(y, xt_1)

            #更新C
            Grad_C= self.DT(self.D(C)-t_y) + self.HT(self.H(C)-xt_1)
            refine_C = C - self.mu_C[i] * Grad_C
            C, c_memo = self.prox_C(refine_C, c_memo)

            Grad_X = xt_1 - self.H(C)
            refine2 = xt_1 - self.mu_x2[i] * Grad_X
            
             # memo2
            if i !=0:
                xt_2, t2  = self.prox_x2(refine2,t1,t2)
            else:
                xt_2, t2  = self.prox_x2(refine2)

            x_t0 = xt_2
            
            # 提取y的深层特征用于下一次迭代
            # t_y = self.extract_y(t_y)
        
            
        # total_loss = total_loss/self.iter_num

        # 重建最终图像
        x_out = self.WAL(x_t0)
        
        return x_out