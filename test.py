import argparse
import logging
import os
import time
import cv2
import numpy as np
import torch
from tqdm import tqdm

import options.options as option
from data import create_dataset
from models import networks
from utils import util


def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def main():
    parser = argparse.ArgumentParser(description="Evaluate DURT-Net")
    parser.add_argument("-opt", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint (.pth).")
    parser.add_argument("--test_gt", type=str, default=None, help="Optional override for test target image directory.")
    parser.add_argument("--test_ref", type=str, default=None, help="Optional override for test reference image directory.")
    parser.add_argument("--mask_path", type=str, default=None, help="Optional override for sampling mask path.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save logs and reconstructed images.")
    parser.add_argument("--save_images", action="store_true", help="Save reconstructed PNG images.")
    args = parser.parse_args()

    opt = option.parse(args.opt, is_train=False)
    dataset_opt = opt["datasets"].get("test", opt["datasets"]["val"])
    if args.test_gt:
        dataset_opt["dataroot_GT"] = args.test_gt
    if args.test_ref:
        dataset_opt["dataroot_Ref"] = args.test_ref
    if args.mask_path:
        dataset_opt["mask_path"] = args.mask_path

    val_set = create_dataset(dataset_opt, train=False)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=1, shuffle=False, num_workers=1, pin_memory=True
    )

    output_dir = args.output_dir or opt["path"]["results_root"]
    save_path = os.path.join(output_dir, "reconstructed")
    os.makedirs(output_dir, exist_ok=True)
    if args.save_images:
        os.makedirs(save_path, exist_ok=True)

    logger = get_logger(os.path.join(output_dir, "test_results.log"))
    logger.info("Number of test images: {:d}".format(len(val_set)))

    model = networks.define_G(opt).cuda()
    model_params = util.get_model_total_params(model)
    logger.info("Model_params: {}".format(model_params))

    state_dict = torch.load(args.checkpoint, map_location="cuda")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    clean_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    model.eval()

    avg_psnr, avg_ssim, avg_rmse = 0.0, 0.0, 0.0
    idx = 0
    time_begin = time.time()

    with torch.no_grad():
        for val_data in tqdm(val_loader):
            im1_lr = val_data["im1_LQ"].cuda()
            im1_gt = val_data["im1_GT"].cuda()
            im2_gt = val_data["im2_GT"].cuda()
            mask = val_data["mask"].cuda()
            filename = val_data["filename"][0]

            pred = model(im1_lr, im2_gt, mask)
            pred_np = np.clip(pred[0, 0].cpu().numpy() * 255.0, 0.0, 255.0)
            gt_np = im1_gt[0, 0].cpu().numpy() * 255.0

            cur_psnr = util.calculate_psnr(pred_np, gt_np)
            cur_ssim = util.calculate_ssim(pred_np, gt_np)
            cur_rmse = util.calculate_rmse(pred_np, gt_np)

            avg_psnr += cur_psnr
            avg_ssim += cur_ssim
            avg_rmse += cur_rmse
            idx += 1

            logger.info(
                "image {}: PSNR: {:.4f} SSIM: {:.4f} RMSE: {:.4f}".format(
                    filename, cur_psnr, cur_ssim, cur_rmse
                )
            )
            if args.save_images:
                cv2.imwrite(os.path.join(save_path, filename), pred_np)

    time_end = time.time()
    avg_psnr /= max(idx, 1)
    avg_ssim /= max(idx, 1)
    avg_rmse /= max(idx, 1)

    logger.info("Average PSNR: {:.4f}".format(avg_psnr))
    logger.info("Average SSIM: {:.4f}".format(avg_ssim))
    logger.info("Average RMSE: {:.4f}".format(avg_rmse))
    logger.info("Total time: {:.4f}s".format(time_end - time_begin))


if __name__ == "__main__":
    main()
