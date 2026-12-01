####################
# define network
####################
def define_G(opt, pretrain=None):
    opt_net = opt['network_G']
    which_model = opt_net['which_model_G']

    if which_model in ('DURTNet', 'DURT-Net', 'MR_final_revise', 'MR_final_revise_learnable_step'):
        import models.modules.durt_net as durt_net
        netG = durt_net.MR_INA(opt_net)
    else:
        raise NotImplementedError('Generator model [{:s}] not recognized'.format(which_model))

    return netG
