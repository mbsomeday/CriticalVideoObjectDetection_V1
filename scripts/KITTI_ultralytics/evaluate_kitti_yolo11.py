"""Run OpenEMMA's nuImages-pretrained YOLO11n on KITTI Tracking image_02.

Exports one prediction JSON per sequence, in the same format as
evaluate_nuscenes_yolo11.py. Only frame-by-frame 2D pedestrian detection is used.
The dataset root must contain training/image_02 or testing/image_02.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def sequence_images(image_root: Path, sequence: str):
    """Return (original KITTI frame number, image path) in chronological order."""
    seq_dir = image_root / sequence
    if not seq_dir.is_dir():
        raise FileNotFoundError(f'Sequence directory not found: {seq_dir}')
    images = [p for p in seq_dir.glob('*.png') if p.is_file()]
    if not images:
        raise ValueError(f'No PNG images found: {seq_dir}')
    if any(not p.stem.isdigit() for p in images):
        raise ValueError(f'Non-numeric KITTI frame filename in {seq_dir}')
    frames = sorted((int(p.stem), p) for p in images)
    if len({idx for idx, _ in frames}) != len(frames):
        raise ValueError(f'Duplicate frame indices in {seq_dir}')
    return frames


def run(args):
    import torch
    from ultralytics import YOLO

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu')

    model = YOLO(str(args.checkpoint))
    if model.task != 'detect':
        raise ValueError(f'Expected a 2D detection model, got {model.task!r}')
    print(f'Model classes: {model.names}')
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    pedestrian_ids = [int(i) for i, name in names.items()
                      if str(name).strip().lower() == 'pedestrian']
    if not pedestrian_ids:
        pedestrian_ids = [int(i) for i, name in names.items()
                          if str(name).strip().lower() == 'person']
    if len(pedestrian_ids) != 1:
        raise ValueError(f'Cannot identify a unique pedestrian class: {names}')
    pedestrian_id = pedestrian_ids[0]
    print(f'Pedestrian class ID: {pedestrian_id} ({names[pedestrian_id]})')
    print(f'Device: {device}; imgsz={args.imgsz}; NMS IoU={args.nms_iou}; max_det={args.max_det}')

    image_root = args.data_root / args.split / 'image_02'
    if not image_root.is_dir():
        raise FileNotFoundError(
            f'KITTI image directory not found: {image_root}. '
            '--data-root must point to the directory containing training/ or testing/.'
        )
    if args.scene.lower() == 'all':
        scene_names = sorted(p.name for p in image_root.iterdir()
                             if p.is_dir() and len(p.name) == 4 and p.name.isdigit())
    else:
        if not args.scene.isdigit() or len(args.scene) > 4:
            raise ValueError('--scene must be a KITTI sequence ID (e.g. 0000) or all')
        scene_names = [args.scene.zfill(4)]
    if not scene_names:
        raise ValueError(f'No KITTI sequences found in {image_root}')

    # Keep all classes through NMS and max_det, then export pedestrian only,
    # matching the original MMDetection script's all-class detection budget.
    saved_files = []

    for scene_name in scene_names:
        samples = sequence_images(image_root, scene_name)
        if args.scene.lower() == 'all':
            # In all mode, --output denotes an output DIRECTORY.
            out_dir = args.output or Path('results')
            if out_dir.suffix.lower() == '.json':
                raise ValueError('When --scene all is used, --output must be a directory, not a .json file')
            out_path = out_dir / f'{args.model}_{scene_name}.json'
        else:
            out_path = args.output or Path(f'{args.model}_{scene_name}.json')
            if out_path.suffix.lower() != '.json':
                raise ValueError('For one scene, --output must be a .json filepath')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames = []

        for progress_idx, (frame_idx, img_path) in enumerate(samples, start=1):
            result = model.predict(
                source=str(img_path), device=device, conf=args.score_thr,
                imgsz=args.imgsz, iou=args.nms_iou, max_det=args.max_det,
                verbose=False, save=False, agnostic_nms=False,
            )[0]
            boxes = result.boxes.cpu()
            detections = []
            for label, score, bbox in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                if int(label) != pedestrian_id or float(score) < args.score_thr:
                    continue
                detections.append({
                    'bbox': [float(v) for v in bbox],
                    'score': float(score),
                    'category': 'pedestrian',
                })
            frames.append({'frame_idx': frame_idx, 'detections': detections})
            print(f'{scene_name}: {progress_idx}/{len(samples)} (frame {frame_idx:06d}) - '
                  f'{len(detections)} pedestrian predictions')

            if args.save_vis:
                from PIL import Image, ImageDraw
                vis_dir = out_path.parent / f'{scene_name}_{args.model}_vis'
                vis_dir.mkdir(parents=True, exist_ok=True)
                with Image.open(img_path) as f:
                    canvas = f.convert('RGB')
                draw = ImageDraw.Draw(canvas)
                for det in detections:
                    draw.rectangle(det['bbox'], outline='red', width=2)
                    draw.text(tuple(det['bbox'][:2]), f"{det['score']:.2f}", fill='red')
                canvas.save(vis_dir / f'{frame_idx:06d}.jpg')

        payload = {
            'model': args.model,
            'checkpoint': args.checkpoint.name,
            'score_threshold': args.score_thr,
            'scene': scene_name,
            'frames': frames,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        saved_files.append(out_path)
        print(f'Saved: {out_path}')

    print(f'Completed {len(saved_files)} scene(s)')
    return saved_files


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split', choices=['training', 'testing'], default='training',
                        help='KITTI Tracking split (ground truth is public for training only)')
    parser.add_argument('--scene', default='all',
                        help="KITTI sequence ID (e.g. 0000) or 'all' for every sequence in the split")
    parser.add_argument('--model', default='yolo11n', help='Output model name/prefix')
    parser.add_argument('--checkpoint', type=Path, default=Path('yolo11n_nuimages.pt'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--score-thr', type=float, default=0.001,
                        help='Export threshold; use a low threshold for AP')
    parser.add_argument('--imgsz', type=int, default=640, help='YOLO inference image size')
    parser.add_argument('--nms-iou', type=float, default=0.5)
    parser.add_argument('--max-det', type=int, default=100, help='All-class detections per image')
    parser.add_argument('--output', type=Path,
                        help='JSON filepath for one scene; output directory when --scene all')
    parser.add_argument('--save-vis', action='store_true')
    args = parser.parse_args()
    if not 0 < args.score_thr <= 1:
        parser.error('--score-thr must be greater than 0 and at most 1')
    if not 0 <= args.nms_iou <= 1 or args.imgsz <= 0 or args.max_det <= 0:
        parser.error('Invalid --nms-iou, --imgsz or --max-det')
    return args


if __name__ == '__main__':
    run(parse_args())
