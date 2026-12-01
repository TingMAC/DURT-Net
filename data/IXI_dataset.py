
import logging
import numpy as np
import cv2
import lmdb
import torch
import torch.utils.data as data
import data.util as util
import os
import random
import torch.fft
import re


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

def crop_k_data(data, scale):
    _,h,w = data.shape
    lr_h = h//scale
    lr_w = w//scale
    top_left_h = h//2-lr_h//2
    top_left_w = w//2-lr_w//2
    croped_data = data[:, top_left_h:(top_left_h+lr_h), top_left_w:(top_left_w+lr_w)]
    return croped_data

def gen_mask(size, scale):
    h,w = size
    mask = torch.zeros(size)
    lr_h = h//scale
    lr_w = w//scale
    top_left_h = h//2-lr_h//2
    top_left_w = w//2-lr_w//2
    mask[top_left_h:(top_left_h+lr_h), top_left_w:(top_left_w+lr_w)] = torch.ones(lr_h,lr_w)
    return mask

class IXI_train(data.Dataset):
    def __init__(self, opt, train):
        super(IXI_train, self).__init__()
        self.gt_root = opt['dataroot_GT']
        self.ref_root = opt.get('dataroot_Ref', None)
        GT_list = sorted(os.listdir(self.gt_root))
        self.GT_paths = [os.path.join(self.gt_root, i) for i in GT_list]
        self.train = train
        if self.train:
            self.crop_size = opt.get('crop_size', 256)
        self.task = opt.get('task', 'rec')
        self.scale = int(opt['scale'])
        self.hr_in = opt.get('hr_in', True)
        self.mask_path = opt.get('mask_path', None)
        if not self.mask_path:
            self.mask_path = os.path.join('masks', f'mask_x{self.scale}_256.png')

    def __len__(self):
        return len(self.GT_paths)

    def __getitem__(self, idx):
        GT_img_path = self.GT_paths[idx]
        filename = os.path.basename(GT_img_path)
        if self.ref_root:
            ref_GT_img_path = os.path.join(self.ref_root, filename)
        else:
            ref_GT_img_path = GT_img_path.replace('T2', 'PD')
        mask_path = self.mask_path

        # read image file
        im1_GT = cv2.imread(GT_img_path, cv2.IMREAD_UNCHANGED)
        im2_GT = cv2.imread(ref_GT_img_path, cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if im1_GT is None:
            raise FileNotFoundError(f'Target image not found: {GT_img_path}')
        if im2_GT is None:
            raise FileNotFoundError(f'Reference image not found: {ref_GT_img_path}')
        if mask is None:
            raise FileNotFoundError(f'Sampling mask not found: {mask_path}')

        im1_GT = torch.tensor(im1_GT).unsqueeze(0).float() / 255.
        im2_GT = torch.tensor(im2_GT).unsqueeze(0).float() / 255.
        mask = torch.tensor(mask)
        mask = mask.unsqueeze(0).float().repeat(2, 1, 1) / 255.

        # FFT
        im1_GT_k = real_to_complex(im1_GT)
        im2_GT_k = real_to_complex(im2_GT)
        # apply mask
        if self.hr_in:
            im1_LQ_k = im1_GT_k * mask
            im2_LQ_k = im2_GT_k * mask
        else:
            im1_LQ_k = crop_k_data(im1_GT_k, self.scale)
            im2_LQ_k = crop_k_data(im2_GT_k, self.scale)
        # IFFT
        im1_LQ = complex_to_real(im1_LQ_k)
        im2_LQ = complex_to_real(im2_LQ_k)

        # random crop
        if self.train:
            _, H, W = im1_GT.shape
            if self.hr_in:
                rnd_h = random.randint(0, max(0, H - self.crop_size))
                rnd_w = random.randint(0, max(0, W - self.crop_size))
                im1_GT = im1_GT[:, rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
                im2_GT = im2_GT[:, rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
                im1_LQ = im1_LQ[:, rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
                im2_LQ = im2_LQ[:, rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
            else:
                rnd_h = random.randint(0, max(0, H // self.scale - self.crop_size))
                rnd_w = random.randint(0, max(0, W // self.scale - self.crop_size))
                rnd_h_HR, rnd_w_HR = int(rnd_h * self.scale), int(rnd_w * self.scale)
                im1_LQ = im1_LQ[:, rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
                im2_LQ = im2_LQ[:, rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
                im1_GT = im1_GT[:, rnd_h_HR:rnd_h_HR + self.crop_size * self.scale, rnd_w_HR:rnd_w_HR + self.crop_size * self.scale]
                im2_GT = im2_GT[:, rnd_h_HR:rnd_h_HR + self.crop_size * self.scale, rnd_w_HR:rnd_w_HR + self.crop_size * self.scale]

        return {'im1_LQ': im1_LQ, 'im1_GT': im1_GT, 'im2_LQ': im2_LQ, 'im2_GT': im2_GT, 'mask': mask, 'filename': filename}


class MRI_dataset(data.Dataset):
    
    def __init__(self, T1_dir, T2_dir, t2_dir):
        self.T1_dir = T1_dir
        self.T2_dir = T2_dir
        self.t2_dir = t2_dir
        self.filesname = os.listdir(T1_dir)


    def __getitem__(self, index):

        T1_path = os.path.join(self.T1_dir, self.filesname[index])
        T2_path = os.path.join(self.T2_dir, self.filesname[index])
        t2_path = os.path.join(self.t2_dir, self.filesname[index])

        T1_img = Image.open(T1_path)
        T2_img = Image.open(T2_path)
        t2_img = Image.open(t2_path)

        # T1_data = np.array(T1_img, dtype=np.float32)
        # T2_data = np.array(T2_img, dtype=np.float32)
        # t2_data = np.array(t2_img, dtype=np.float32)

        T1_data = np.array(T1_img, dtype=np.float32) / 255.
        T2_data = np.array(T2_img, dtype=np.float32) / 255.
        t2_data = np.array(t2_img, dtype=np.float32) / 255.

        T1 = torch.from_numpy(T1_data)
        T2 = torch.from_numpy(T2_data)
        t2 = torch.from_numpy(t2_data)

        return T1, T2, t2

    def __len__(self):
        return len(self.filesname)
