import logging
from collections import OrderedDict
import torch.nn.functional as F
import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
import models.networks as networks
import models.lr_scheduler as lr_scheduler
from .base_model import BaseModel
from torchvision import models
import cv2
import torch.fft
from matplotlib import pyplot as plt
import os
import numpy as np

logger = logging.getLogger('base')

def ssim(img1, img2):
    """
    Compute SSIM (Structural Similarity Index) for PyTorch tensors.
    img1, img2: Tensors with shape (H, W) and values in [0, 255].
    """
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    # Ensure input is float
    img1 = img1.to(torch.float32)
    img2 = img2.to(torch.float32)

    # Gaussian kernel
    kernel = torch.tensor(cv2.getGaussianKernel(11, 1.5), dtype=torch.float32)
    window = kernel @ kernel.T
    window = window.to(img1.device).unsqueeze(0).unsqueeze(0)

    # Mean values
    mu1 = F.conv2d(img1.unsqueeze(0).unsqueeze(0), window, padding=5).squeeze()
    mu2 = F.conv2d(img2.unsqueeze(0).unsqueeze(0), window, padding=5).squeeze()

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    # Variances and covariance
    sigma1_sq = F.conv2d((img1**2).unsqueeze(0).unsqueeze(0), window, padding=5).squeeze() - mu1_sq
    sigma2_sq = F.conv2d((img2**2).unsqueeze(0).unsqueeze(0), window, padding=5).squeeze() - mu2_sq
    sigma12 = F.conv2d((img1 * img2).unsqueeze(0).unsqueeze(0), window, padding=5).squeeze() - mu1_mu2

    # SSIM map
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean().item()

def calculate_ssim(img1, img2):
    '''calculate SSIM

    '''
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 4:
        batch = img1.shape[0]
        ssims = []
        for i in range(batch):
            if img1.shape[1] == 3:  # RGB images in batch
                channel_ssims = []
                for c in range(3):  # Loop through each channel
                    channel_ssims.append(ssim(img1[i, c], img2[i, c]))
                ssims.append(np.array(channel_ssims).mean())  # Average over channels
            elif img1.shape[1] == 1:  # Single-channel images in batch
                ssims.append(ssim(np.squeeze(img1[i, 0]), np.squeeze(img2[i, 0])))
            else:
                raise ValueError('Unsupported number of channels: {}'.format(img1.shape[1]))
    else:
        raise ValueError('Wrong input image dimensions.')
    
    return np.array(ssims).mean()


def vis_img(img, fname, ftype ,output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure()
    plt.imshow(img, cmap='gray')
    figname = fname + '_' + ftype + '.png'
    figpath = os.path.join(output_dir, figname)
    plt.savefig(figpath)

class BaseModel(BaseModel):
    def __init__(self, opt):
        super(BaseModel, self).__init__(opt)
        self.stage = opt['stage']

        if opt['dist']:
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = -1  # non dist training
        train_opt = opt['train']
        self.dwt = opt["dwt"]
        self.which_dataset = opt["mode"]
        self.iter_num = opt['network_G']['stages']

        # define network and load pretrained models
        self.netG = networks.define_G(opt).to(self.device)
        
        if opt['dist']:
            self.netG = DistributedDataParallel(self.netG, device_ids=[torch.cuda.current_device()], find_unused_parameters=True)
        else:
            self.netG = DataParallel(self.netG)
        # print network
        self.print_network()
        self.load()

        if self.is_train:
            self.netG.train()

            #### loss
            loss_type = train_opt['pixel_criterion']
            if loss_type == 'l1':
                self.cri_pix = nn.L1Loss().to(self.device)
            elif loss_type == 'l2':
                self.cri_pix = nn.MSELoss(reduction='sum').to(self.device)
            elif loss_type == 'cb':
                self.cri_pix = CharbonnierLoss().to(self.device)
            elif loss_type == 'lp':
                self.cri_pix = LapLoss(max_levels=5).to(self.device)
            # elif loss_type == 'ssim':
            #     self.cri_pix = calculate_ssim().to(self.device)
            else:
                raise NotImplementedError('Loss type [{:s}] is not recognized.'.format(loss_type))


            #### optimizers
            wd_G = train_opt['weight_decay_G'] if train_opt['weight_decay_G'] else 0
            optim_params = []
            for k, v in self.netG.named_parameters():
                if v.requires_grad:
                    optim_params.append(v)
                else:
                    if self.rank <= 0:
                        logger.warning('Params [{:s}] will not optimize.'.format(k))

            self.optimizer_G = torch.optim.Adam(optim_params, lr=train_opt['lr_G'],
                                                weight_decay=wd_G,
                                                betas=(train_opt['beta1'], train_opt['beta2']))
            # self.optimizer_G = torch.optim.SGD(optim_params, lr=train_opt['lr_G'], momentum=0.9, weight_decay=wd_G)
            self.optimizers.append(self.optimizer_G)
            #### schedulers
            if train_opt['lr_scheme'] == 'MultiStepLR':
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.MultiStepLR_Restart(optimizer, train_opt['lr_steps'],
                                                         restarts=train_opt['restarts'],
                                                         weights=train_opt['restart_weights'],
                                                         gamma=train_opt['lr_gamma'],
                                                         clear_state=train_opt['clear_state']))
            elif train_opt['lr_scheme'] == 'CosineAnnealingLR_Restart':
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.CosineAnnealingLR_Restart(
                            optimizer, train_opt['T_period'], eta_min=train_opt['eta_min'],
                            restarts=train_opt['restarts'], weights=train_opt['restart_weights']))
            else:
                raise NotImplementedError()

            self.log_dict = OrderedDict()

    
    def feed_data(self, data):   

        self.im1_lr = data['im1_LQ'].to(self.device)
        self.im1_gt = data['im1_GT'].to(self.device)
        self.im2_lr = data['im2_LQ'].to(self.device)
        self.im2_gt = data['im2_GT'].to(self.device)
        self.mask = data['mask'].to(self.device)

        if self.which_dataset == 'fastmri':
            self.im1_mean = data['mean_1'].to(self.device)
            self.im2_mean = data['mean_2'].to(self.device)
            self.im1_std = data['std_1'].to(self.device)
            self.im2_std = data['std_2'].to(self.device)


    def set_params_lr_zero(self):
        # fix normal module
        self.optimizers[0].param_groups[0]['lr'] = 0



    # def optimize_parameters(self, epoch, total_epoch):
    #     self.optimizer_G.zero_grad()
    #     self.fake_1 , xt_1_values, xt_2_values = self.netG(self.im1_lr, self.im2_gt, self.mask, self.im1_gt)
    #     l_pix = self.cri_pix(self.fake_1, self.im1_gt)

    #     # calculate the weights of loss functions
    #     weights = [1 / (2 ** (i + 1)) for i in range(self.iter_num)]
    #     weights = weights[::-1]

    #     l_inter = 0
    #     for i in range(self.iter_num):
    #         loss1=self.cri_pix(xt_1_values[i], self.im1_gt)
    #         loss2=self.cri_pix(xt_2_values[i],self.im1_gt)
    #         l_inter += weights[i] * (loss1+loss2)

    #     total_loss = l_pix + l_inter

    #     total_loss.backward()
    #     self.optimizer_G.step()
    #     self.log_dict['l_pix'] = total_loss.item()

    
    def optimize_parameters(self, epoch, total_epoch):
        self.optimizer_G.zero_grad()
        
        self.fake_1 = self.netG(self.im1_lr, self.im2_gt, self.mask)
        # l_pix = calculate_ssim(self.fake_1, self.im1_gt)
        l_pix = self.cri_pix(self.fake_1, self.im1_gt) 
        
        total_loss = l_pix
        total_loss.backward()
        self.optimizer_G.step()
        self.log_dict['l_pix'] = l_pix.item()
    
    def test(self):
        self.netG.eval()
        with torch.no_grad():

            self.fake_H= self.netG(self.im1_lr, self.im2_gt, self.mask)

        self.netG.train()

    def get_current_log(self):
        return self.log_dict
    
    def get_current_visuals(self, need_GT=True):

        out_dict = OrderedDict()
        if self.which_dataset == 'fastmri':
            out_dict['im1_restore'] = out_dict['im1_restore']*self.im1_std.cpu() + self.im1_mean.cpu()
            out_dict['im1_GT'] = out_dict['im1_GT']*self.im1_std.cpu() + self.im1_mean.cpu()
        else:
            out_dict['im1_restore'] = self.fake_H.detach().float().cpu()
            out_dict['im1_GT'] = self.im1_gt.detach().float().cpu() 
        
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)
        if self.rank <= 0:
            logger.info('Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
            logger.info(s)

    def load(self):
        load_path_G = self.opt['path']['pretrain_model_G']
        if load_path_G is not None:
            logger.info('Loading model for G [{:s}] ...'.format(load_path_G))
            self.load_network(load_path_G, self.netG, self.opt['path']['strict_load'])

    def save(self, iter_label, epoch=None):
        if epoch != None:
            self.save_network(self.netG, 'G', iter_label, str(epoch))
        else:
            self.save_network(self.netG, 'G', iter_label)
