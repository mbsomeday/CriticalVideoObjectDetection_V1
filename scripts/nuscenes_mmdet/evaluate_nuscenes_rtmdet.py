"""Run MMDetection RTMDet-m (COCO) on nuScenes CAM_FRONT keyframes.

Output schema matches evaluate_nuscenes_all.py / evaluate_nuscenes_yolo11.py.
Use a local MMDetection 3.x source checkout and the matching detector checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


MODEL_NAME = 'rtmdet'
MODEL_CONFIG = Path('configs/rtmdet/rtmdet_m_8xb32-300e_coco.py')
MODEL_TYPE = 'RTMDet'


def scene_samples(nusc, name):
    scene = next((s for s in nusc.scene if s['name'] == name), None)
    if scene is None:
        raise ValueError(f'Scene {name!r} not found')
    token = scene['first_sample_token']
    index = 0
    while token:
        sample = nusc.get('sample', token)
        yield index, sample
        token = sample['next']
        index += 1


def build_model(args):
    root = args.mmdet_root.resolve()
    if not (root / 'mmdet' / '__init__.py').is_file():
        raise FileNotFoundError(f'MMDetection source repository not found: {root}')
    sys.path.insert(0, str(root))

    import torch
    from mmcv.transforms import Compose
    from mmengine.config import Config
    from mmdet.apis import init_detector
    from mmdet.utils import register_all_modules
    from mmdet.evaluation import get_classes

    config = (args.config or root / MODEL_CONFIG).resolve()
    checkpoint = args.checkpoint.resolve()
    if not config.is_file():
        raise FileNotFoundError(f'Model config not found: {config}')
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    if any(x in checkpoint.name.lower() for x in ('rotated_rtmdet', 'dota', 'rtmdet-r_')):
        raise ValueError('Rotated/DOTA checkpoints do not support COCO person detection. '
                         'Use the standard RTMDet-m COCO checkpoint.')
    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu or a CUDA environment')

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(config))
    expected_type = MODEL_TYPE
    if cfg.model.type != expected_type or cfg.model.bbox_head.num_classes != 80:
        raise ValueError(f'Expected an 80-class COCO {expected_type} config, got '
                         f'{cfg.model.type}, {cfg.model.bbox_head.num_classes} classes')
    # Complete detector checkpoint: no separate pretrained backbone download.
    cfg.model.backbone.init_cfg = None
    cfg.model.test_cfg.score_thr = args.score_thr
    if args.nms_iou is not None:
        cfg.model.test_cfg.nms.iou_threshold = args.nms_iou
    if args.max_det is not None:
        cfg.model.test_cfg.max_per_img = args.max_det

    # Retain model-specific resizing/padding; remove GT annotation loading.
    pipeline_cfg = [t for t in cfg.test_dataloader.dataset.pipeline
                    if t['type'] not in ('LoadAnnotations', 'mmdet.LoadAnnotations')]
    cfg.test_dataloader.dataset.pipeline = pipeline_cfg
    cfg.test_pipeline = pipeline_cfg
    model = init_detector(cfg, str(checkpoint), device=device, palette='random')
    pipeline = Compose(pipeline_cfg)

    classes = tuple(model.dataset_meta.get('classes', ()))
    expected = tuple(get_classes('coco'))
    # COCO metadata uses spaces, while get_classes('coco') may use underscores.
    def normalize(name):
        return name.lower().replace('_', ' ').strip()

    if (tuple(map(normalize, classes)) != tuple(map(normalize, expected))
            or model.bbox_head.num_classes != len(expected)):
        raise RuntimeError('Expected the official 80-class COCO checkpoint; '
                           f'got classes={classes}, head={model.bbox_head.num_classes}')
    pedestrian_id = classes.index('person')
    print(f'Config: {config}')
    print(f'Checkpoint: {checkpoint}')
    print(f'Device: {device}; pedestrian class: {pedestrian_id} ({classes[pedestrian_id]})')
    print(f'Model test config: {model.bbox_head.test_cfg}')
    return model, pipeline, pedestrian_id


def extract_detections(result, pedestrian_id, score_thr):
    instances = result.pred_instances
    # Do not transfer the instance segmentation masks to CPU.
    labels = instances.labels.detach().cpu().tolist()
    scores = instances.scores.detach().cpu().tolist()
    boxes = instances.bboxes.detach().cpu().tolist()
    return [
        {'bbox': [float(v) for v in bbox], 'score': float(score), 'category': 'pedestrian'}
        for label, score, bbox in zip(labels, scores, boxes)
        if int(label) == pedestrian_id and float(score) >= score_thr
    ]


def run(args):
    model, pipeline, pedestrian_id = build_model(args)
    from nuscenes.nuscenes import NuScenes
    from mmdet.apis import inference_detector

    nusc = NuScenes(version=args.version, dataroot=str(args.data_root), verbose=False)
    all_scenes = args.scene.lower() == 'all'
    scene_names = [s['name'] for s in nusc.scene] if all_scenes else [args.scene]
    if not scene_names:
        raise ValueError('No scenes found in the requested dataset')
    saved_files = []

    for scene_name in scene_names:
        samples = list(scene_samples(nusc, scene_name))
        if all_scenes:
            out_dir = args.output or Path('results')
            if out_dir.suffix.lower() == '.json':
                raise ValueError('When --scene all is used, --output must be a directory')
            out_path = out_dir / f'{MODEL_NAME}_{scene_name}.json'
        else:
            out_path = args.output or Path(f'{MODEL_NAME}_{scene_name}.json')
            if out_path.suffix.lower() != '.json':
                raise ValueError('For one scene, --output must be a .json filepath')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames = []

        for frame_idx, sample in samples:
            sd = nusc.get('sample_data', sample['data']['CAM_FRONT'])
            img_path = Path(nusc.dataroot) / sd['filename']
            if not img_path.is_file():
                raise FileNotFoundError(f'CAM_FRONT image missing: {img_path}')

            result = inference_detector(model, str(img_path), test_pipeline=pipeline)
            detections = extract_detections(result, pedestrian_id, args.score_thr)
            # Keep even frames with zero detections, and preserve the original frame_idx.
            frames.append({'frame_idx': frame_idx, 'detections': detections})
            del result
            print(f'{scene_name}: {frame_idx + 1}/{len(samples)} - '
                  f'{len(detections)} pedestrian predictions', flush=True)

            if args.save_vis:
                from PIL import Image, ImageDraw
                vis_dir = out_path.parent / f'{scene_name}_{MODEL_NAME}_vis'
                vis_dir.mkdir(parents=True, exist_ok=True)
                with Image.open(img_path) as f:
                    canvas = f.convert('RGB')
                draw = ImageDraw.Draw(canvas)
                for det in detections:
                    draw.rectangle(det['bbox'], outline='red', width=2)
                    draw.text(tuple(det['bbox'][:2]), f"{det['score']:.2f}", fill='red')
                canvas.save(vis_dir / f'{frame_idx:03d}.jpg')

        payload = {
            'model': MODEL_NAME,
            'checkpoint': args.checkpoint.name,
            'score_threshold': args.score_thr,
            'scene': scene_name,
            'frames': frames,
        }
        # Atomic per-scene write: an interrupted run cannot leave a partial JSON.
        tmp_path = out_path.with_suffix('.json.tmp')
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp_path.replace(out_path)
        saved_files.append(out_path)
        print(f'Saved: {out_path}', flush=True)

    print(f'Completed {len(saved_files)} scene(s)')
    return saved_files


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mmdet-root', type=Path, required=True,
                        help='Local MMDetection source repository root')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--version', default='v1.0-trainval')
    parser.add_argument('--scene', default='all', help="Scene name or 'all'")
    parser.add_argument('--config', type=Path, help='Override the official model config')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--score-thr', type=float, default=0.001,
                        help='Export threshold; use a low threshold for AP')
    parser.add_argument('--nms-iou', type=float, default=None,
                        help='RTMDet only: optional NMS IoU override (official default: 0.65)')
    parser.add_argument('--max-det', type=int, default=None,
                        help='Optional all-class max detections (official default: 300)')
    parser.add_argument('--output', type=Path,
                        help='JSON filepath for one scene; output directory when --scene all')
    parser.add_argument('--save-vis', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.score_thr <= 1:
        parser.error('--score-thr must be between 0 and 1')
    if args.nms_iou is not None and not 0 <= args.nms_iou <= 1:
        parser.error('--nms-iou must be between 0 and 1')
    if args.max_det is not None and args.max_det <= 0:
        parser.error('--max-det must be positive')
    return args


if __name__ == '__main__':
    run(parse_args())
