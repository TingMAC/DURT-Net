"""Evaluate trusted local DURT-Net checkpoints with explicit configuration."""
import argparse
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', default='results/evaluation')
    parser.add_argument('--gpu', default='0', help='One physical CUDA GPU index')
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    if ',' in args.gpu:
        parser.error('Select one GPU only.')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import cv2
    import numpy as np
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from data.paired_mri import PairedMRIDataset
    from models.modules.MR_final import MR_INA
    from utils.util import calculate_psnr, calculate_ssim, calculate_rmse

    if not torch.cuda.is_available():
        raise RuntimeError('Evaluation requires CUDA and a compiled DCNv2 extension.')
    with open(args.config, encoding='utf-8') as stream:
        opt = yaml.safe_load(stream)
    if opt['network_G']['which_model_G'] != 'MR_final':
        raise ValueError('Only the released MR_final architecture is supported.')
    dataset = PairedMRIDataset(opt['dataset'])
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=opt['dataset'].get('n_workers', 0))
    model = MR_INA(opt['network_G']).cuda()
    # Load only checkpoints obtained from a trusted source.
    state = torch.load(args.checkpoint, map_location='cpu')
    state = {key[7:] if key.startswith('module.') else key: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'metrics.csv').exists():
        raise FileExistsError('Choose a new output directory to preserve existing metrics.')
    if args.save_images:
        (output / 'images').mkdir(exist_ok=True)
    rows = []
    with torch.no_grad():
        for batch in tqdm(loader):
            pred = model(batch['im1_LQ'].cuda(), batch['im2_GT'].cuda(), batch['mask'].cuda())
            pred = pred[0, 0].cpu().numpy() * 255.0
            target = batch['im1_GT'][0, 0].numpy() * 255.0
            if not np.isfinite(pred).all():
                raise ValueError('Non-finite prediction: {}'.format(batch['filename'][0]))
            rows.append({'filename': batch['filename'][0],
                         'psnr': calculate_psnr(pred, target),
                         'ssim': calculate_ssim(pred, target),
                         'rmse': calculate_rmse(pred, target)})
            if args.save_images:
                cv2.imwrite(str(output / 'images' / batch['filename'][0]),
                            np.clip(np.rint(pred), 0, 255).astype(np.uint8))
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['filename', 'psnr', 'ssim', 'rmse'])
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: float(np.mean([row[key] for row in rows])) for key in ('psnr', 'ssim', 'rmse')}
    summary.update(images=len(rows), total_parameters=sum(p.numel() for p in model.parameters()),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    # JSON uses strings for inf instead of emitting non-standard numeric tokens.
    summary = {k: (str(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in summary.items()}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (output / 'evaluation_config.yaml').write_text(yaml.safe_dump(opt, sort_keys=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
