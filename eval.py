"""Evaluate SALOR on Pascal VOC 2012 validation (21 classes)."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

from mmengine.config import Config
from mmengine.runner import Runner
import salor_model  # register model and diagnostic hook


def main():
    parser = argparse.ArgumentParser(description='SALOR: PA-QK/KK + Gaussian Omega + RGB8 RW3 + upward projection')
    parser.add_argument('--config', default=str(ROOT / 'configs/cfg_voc21_salor.py'))
    parser.add_argument('--work-dir', default=str(ROOT / 'work_dirs/voc21'))
    parser.add_argument('--data-root', required=True, help='Path to VOCdevkit/VOC2012')
    parser.add_argument('--checkpoint', required=True, help='Path to CLIP ViT-B/16 checkpoint')
    parser.add_argument('--max-images', type=int, default=None, help='Smoke only; omit for all 1449 validation images')
    parser.add_argument('--verify-reference', action='store_true', help='Fail if full VOC21 mIoU differs from 62.09 by more than 0.02 points')
    args = parser.parse_args()
    if args.verify_reference and args.max_images is not None:
        parser.error('--verify-reference requires evaluation of the full validation split')
    cfg = Config.fromfile(args.config)
    cfg.work_dir = str(Path(args.work_dir).resolve())
    work = Path(cfg.work_dir)
    if (work / 'salor_diagnostics.json').exists():
        raise FileExistsError(f'Completed run already exists: {work}. Choose a new --work-dir.')
    data = Path(args.data_root).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    split = data / cfg.test_dataloader.dataset.ann_file
    ids = split.read_text().splitlines()
    ids = [name.strip() for name in ids if name.strip()]
    if len(ids) != 1449:
        raise ValueError(f'Expected the 1449-image VOC2012 val split, got {len(ids)}')
    for name in ids:
        for path in (data / 'JPEGImages' / (name + '.jpg'), data / 'SegmentationClass' / (name + '.png')):
            if not path.is_file():
                raise FileNotFoundError(path)
    cfg.data_root = str(data)
    cfg.test_dataloader.dataset.data_root = str(data)
    cfg.model.clip_path = str(checkpoint)
    cfg.model.name_path = str(ROOT / 'configs/cls_voc21.txt')
    cfg.model.json_path = str(ROOT / 'configs/cls_voc21.json')
    if args.max_images is not None:
        if not 1 <= args.max_images <= len(ids):
            raise ValueError('--max-images must be between 1 and 1449')
        cfg.test_dataloader.dataset.indices = args.max_images
    cfg.default_hooks.pop('visualization', None)
    # Fail immediately if any preserved local implementation resolves outside SALOR.
    import clip.model
    import salor_text as text_module
    import salor_visual as graph_module
    for module in (clip.model, text_module, graph_module):
        if not Path(module.__file__).resolve().is_relative_to(ROOT):
            raise ImportError(f'External source imported: {module.__file__}')
    runner = Runner.from_cfg(cfg)
    metrics = runner.test()
    report = json.loads((work / 'salor_diagnostics.json').read_text())
    expected_images = args.max_images or 1449
    assert report['images'] == expected_images, report
    assert report['settings']['neighbors'] == 8
    assert report['settings']['beta'] == [0.5, 0.3, 0.2]
    assert report['gaussian_prior_std'] == 5.0
    assert report['propagation_alpha'] == 0.85 and report['text_mode'] == 'upward_projection'
    assert report['mean_diagnostics']['spatial_row_error'] < 1e-5
    result = {'status': 'PASS', 'images': expected_images, 'metrics': metrics,
              'reference_mIoU': 62.09, 'full_validation': args.max_images is None,
              'source_root': str(ROOT), 'checkpoint': str(checkpoint), 'data_root': str(data)}
    if args.max_images is None:
        result['mIoU_difference'] = round(float(metrics['mIoU']) - 62.09, 4)
        result['reference_reproduced'] = abs(result['mIoU_difference']) <= 0.02
        if args.verify_reference and not result['reference_reproduced']:
            result['status'] = 'METRIC_MISMATCH'
    (work / 'validation_result.json').write_text(json.dumps(result, indent=2) + '\n')
    print('SALOR_VALIDATION ' + json.dumps(result), flush=True)
    if result['status'] != 'PASS':
        raise RuntimeError('Full validation did not reproduce reference mIoU within 0.02')


if __name__ == '__main__':
    main()
