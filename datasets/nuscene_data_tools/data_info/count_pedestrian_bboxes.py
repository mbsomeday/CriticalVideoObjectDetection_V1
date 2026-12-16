#!/usr/bin/env python3
"""Count all evaluable pedestrian GT bboxes by zone in nuScenes CAM_FRONT.

Uses the same devkit visibility, clipped GT projection, backward-difference
speed and distance thresholds as evaluate_detection_metrics.py (vertical version).
No angle filtering, no model predictions or original image files required.
One visible pedestrian annotation in one keyframe counts as one bbox.
"""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np

PEDESTRIAN_TYPES = {
    'human.pedestrian.adult', 'human.pedestrian.child',
    'human.pedestrian.construction_worker', 'human.pedestrian.police_officer',
}


def load_devkit():
    # Lazy import lets --help work without the installed SDK.
    try:
        from nuscenes.utils.data_classes import Box
        from nuscenes.utils.geometry_utils import BoxVisibility, box_in_image, view_points
        from pyquaternion import Quaternion
        from shapely.geometry import MultiPoint, box
    except ImportError as exc:
        raise ImportError('Install dependencies: pip install nuscenes-devkit pyquaternion shapely ijson') from exc
    return Box, BoxVisibility, box_in_image, view_points, Quaternion, MultiPoint, box

def read_json(path):
    with open(path, encoding='utf-8-sig') as f:
        return json.load(f)

def stream_array(path):
    """Stream a JSON array, without loading the 646 MB ego_pose table."""
    try:
        import ijson
    except ImportError:
        ijson = None
    if ijson is not None:
        with open(path, 'rb') as f:
            yield from ijson.items(f, 'item', use_float=True)
        return
    decoder = json.JSONDecoder()
    with open(path, encoding='utf-8-sig') as f:
        buf = ''; pos = 0; eof = False; state = 'start'
        while True:
            if len(buf)-pos < 65536 and not eof:
                buf = buf[pos:]; pos = 0
                chunk = f.read(1024*1024); buf += chunk; eof = not chunk
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos == len(buf):
                if eof: raise ValueError(f'Incomplete JSON array: {path}')
                continue
            c = buf[pos]
            if state == 'start':
                if c != '[': raise ValueError(f'Expected array: {path}')
                pos += 1; state = 'first'; continue
            if state == 'separator':
                if c == ']': return
                if c != ',': raise ValueError(f'Expected comma: {path}')
                pos += 1; state = 'item'; continue
            if state == 'first' and c == ']': return
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof: raise
                buf = buf[pos:]; pos = 0
                chunk = f.read(1024*1024); buf += chunk; eof = not chunk
                continue
            yield obj
            pos = end; state = 'separator'

def index(path):
    return {x['token']: x for x in read_json(path)}

def project_bbox(ann, pose_xyz, pose_q, cam, width, height, sdk):
    """Use exactly the SDK's visibility test; produce a clipped xyxy 2D GT box.

    This is the same BoxVisibility.ANY predicate used by get_sample_data on
    keyframes. Do not initialize NuScenes with the split annotation directory:
    its constructor requires all consolidated tables and map files.
    """
    Box, BoxVisibility, box_in_image, view_points, Quaternion, MultiPoint, image_box = sdk
    gt_box = Box(ann['translation'], ann['size'], Quaternion(ann['rotation']))
    gt_box.translate(-pose_xyz)
    gt_box.rotate(pose_q.inverse)
    gt_box.translate(-cam['t'])
    gt_box.rotate(cam['q_inverse'])
    if not box_in_image(gt_box, cam['K'], (width, height), vis_level=BoxVisibility.ANY):
        return None
    # ANY requires every corner to be in front of the camera (depth > 0.1 m).
    # Clip the convex hull of projected corners to the image canvas, then
    # take the enclosing 2D bbox for IoU matching.
    uv = view_points(gt_box.corners(), cam['K'], normalize=True)[:2, :].T
    clipped = MultiPoint(uv).convex_hull.intersection(image_box(0, 0, width, height))
    if clipped.is_empty or clipped.area <= 0:
        return None
    return np.asarray(clipped.bounds, dtype=float)

def frame_rows(path):
    samples=sorted(read_json(path/'sample.json'),key=lambda x:x['timestamp'])
    front={}
    for row in read_json(path/'sample_data.json'):
        if row['is_key_frame'] and 'CAM_FRONT' in Path(row['filename'].replace('\\','/')).parts:
            token=row['sample_token']
            if token in front: raise ValueError(f'Duplicate CAM_FRONT keyframe: {path}, {token}')
            front[token]=row
    if len(front)!=len(samples) or any(s['token'] not in front for s in samples):
        raise ValueError(f'Missing CAM_FRONT keyframes: {path}')
    return sorted(front.values(),key=lambda x:x['timestamp'])

def speeds(frames, poses):
    xy=np.array([poses[x['ego_pose_token']]['translation'][:2] for x in frames])
    t=np.array([x['timestamp'] for x in frames],dtype=np.int64)
    if len(t)<2 or np.any(np.diff(t)<=0): raise ValueError('Invalid keyframe timestamps for speed calculation')
    dist=np.linalg.norm(np.diff(xy,axis=0),axis=1); dt=np.diff(t)/1e6
    # Same backward difference as count_pedestrian_zone_frames.py.
    v=np.empty(len(t)); v[1:]=dist/dt; v[0]=v[1]
    return v

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anno_split', type=Path, default=Path(r'E:\Dataset\nuScenes\data\sets\nuscenes_full\metadata\anno_split'))
    parser.add_argument('--meta_anno', type=Path, default=Path(r'E:\Dataset\nuScenes\data\sets\nuscenes_full\metadata\v1.0-trainval'))
    parser.add_argument('--output', type=Path, default=Path('../dataset_info/pedestrian_bbox_statistics'))
    parser.add_argument('--a_max', type=float, default=7.0)
    parser.add_argument('--safety_margin', type=float, default=2.0)
    parser.add_argument('--warning_time', type=float, default=7.0)
    parser.add_argument('--allow_partial', action='store_true', help='Allow a subset of metadata scenes.')
    args = parser.parse_args()
    if not (all(math.isfinite(x) for x in (args.a_max,args.safety_margin,args.warning_time))
            and args.a_max > 0 and args.safety_margin >= 0 and args.warning_time > 0):
        parser.error('Invalid zone parameters.')
    for path in (args.anno_split, args.meta_anno):
        if not path.is_dir():
            parser.error(f'Input directory not found: {path}')
    return args


GROUPS = ('all', 'case1', 'case2', 'other')
ZONE_FIELDS = {1:'safety_zone_bbox', 2:'warning_zone_bbox', 3:'danger_zone_bbox'}
METRICS = ('total_pedestrian_bbox', *ZONE_FIELDS.values())


def summarize_scene(scene, keyframe_count, tracks):
    """Cases are scene-local; other includes safety-only/danger-only tracks."""
    groups = {g:Counter() for g in GROUPS}
    for counts in tracks.values():
        group = ('case1' if counts[3] else 'case2') if counts[2] else 'other'
        groups[group].update(counts)
        groups['all'].update(counts)
    row = {'scene':scene, 'keyframe_count':keyframe_count}
    for group, counts in groups.items():
        row[f'{group}_total_pedestrian_bbox'] = sum(counts.values())
        for zone, metric in ZONE_FIELDS.items():
            row[f'{group}_{metric}'] = counts[zone]
    for metric in METRICS:
        if row[f'all_{metric}'] != sum(row[f'{g}_{metric}'] for g in GROUPS[1:]):
            raise ValueError(f'Inconsistent bbox counts: {scene}, {metric}')
    if row['all_total_pedestrian_bbox'] != sum(row[f'all_{m}'] for m in ZONE_FIELDS.values()):
        raise ValueError(f'Inconsistent zone counts: {scene}')
    return row


def count_scenes(args):
    sdk = load_devkit()
    Quaternion = sdk[4]
    meta = args.meta_anno
    expected = {s['name'] for s in read_json(meta/'scene.json')}
    required = ('sample.json','sample_data.json','sample_annotation.json')
    available = {p.name:p for p in args.anno_split.iterdir() if p.is_dir() and all((p/f).is_file() for f in required)}
    missing = expected - available.keys()
    if missing and not args.allow_partial:
        raise ValueError(f'{len(missing)}/{len(expected)} metadata scenes missing/incomplete; examples: {sorted(missing)[:5]}. Use --allow_partial only intentionally.')
    chosen = sorted(expected & available.keys())
    if not chosen:
        raise ValueError('No matching annotation scenes.')
    print(f'Processing {len(chosen)}/{len(expected)} metadata scenes at CAM_FRONT keyframes', flush=True)
    cats = index(meta/'category.json')
    instances = index(meta/'instance.json')
    calib = index(meta/'calibrated_sensor.json')
    pedestrian_ids = {k for k,x in instances.items() if cats[x['category_token']]['name'] in PEDESTRIAN_TYPES}
    if not pedestrian_ids:
        raise ValueError('No pedestrian instances found in metadata.')
    front = {s:frame_rows(available[s]) for s in chosen}
    needed = {f['ego_pose_token'] for frames in front.values() for f in frames}
    poses = {}
    print(f'Loading {len(needed)} required camera ego poses...', flush=True)
    for p in stream_array(meta/'ego_pose.json'):
        if p['token'] in needed:
            poses[p['token']] = p
            if len(poses) == len(needed):
                break
    if len(poses) != len(needed):
        raise ValueError(f'Missing {len(needed)-len(poses)} camera ego poses.')
    cameras = {}
    for frames in front.values():
        for f in frames:
            token = f['calibrated_sensor_token']
            if token not in cameras:
                c = calib[token]
                cameras[token] = {'t':np.array(c['translation'],dtype=float),
                                  'q_inverse':Quaternion(c['rotation']).inverse,
                                  'K':np.array(c['camera_intrinsic'],dtype=float)}
    rows = []
    try:
        from tqdm import tqdm
        iterator = tqdm(chosen, desc='Counting zones')
    except ImportError:
        iterator = chosen
    for s in iterator:
        frames = front[s]
        v = speeds(frames, poses)
        anns = defaultdict(list)
        for a in read_json(available[s]/'sample_annotation.json'):
            if a['instance_token'] not in instances:
                raise ValueError(f'Unknown annotation instance in {s}')
            if a['instance_token'] in pedestrian_ids:
                anns[a['sample_token']].append(a)
        tracks = defaultdict(Counter)
        for i, f in enumerate(frames):
            pose = poses[f['ego_pose_token']]
            xyz = np.asarray(pose['translation'],dtype=float)
            pose_q = Quaternion(pose['rotation'])
            cam = cameras[f['calibrated_sensor_token']]
            danger = v[i]**2/(2*args.a_max)+args.safety_margin
            warning = danger+args.warning_time*v[i]
            seen = set()
            for a in anns[f['sample_token']]:
                inst = a['instance_token']
                if inst in seen:
                    raise ValueError(f'Duplicate pedestrian annotation: {s}, frame {i}, {inst}')
                seen.add(inst)
                # Same official SDK visibility + valid clipped bbox as evaluation.
                if project_bbox(a,xyz,pose_q,cam,f['width'],f['height'],sdk) is None:
                    continue
                distance = float(np.linalg.norm((np.asarray(a['translation'])-xyz)[:2]))
                zone = 3 if distance <= danger else 2 if distance <= warning else 1
                tracks[inst][zone] += 1
        rows.append(summarize_scene(s, len(frames), tracks))
    return rows, len(expected)



def write_outputs(args, rows, expected_scenes):
    args.output.mkdir(parents=True, exist_ok=True)
    totals = {f'{g}_{m}':sum(r[f'{g}_{m}'] for r in rows) for g in GROUPS for m in METRICS}
    total = totals['all_total_pedestrian_bbox']
    summary_path = args.output/'pedestrian_bbox_summary.csv'
    with summary_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric','all','case1','case2','other','percentage_of_all_bbox'])
        for m in METRICS:
            writer.writerow([m, *(totals[f'{g}_{m}'] for g in GROUPS),
                             100*totals[f'all_{m}']/total if total else ''])
    per_scene_path = args.output/'pedestrian_bbox_per_scene.csv'
    fields = ['scene','keyframe_count', *(f'{g}_{m}' for g in GROUPS for m in METRICS)]
    with per_scene_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    coverage_path = args.output/'pedestrian_bbox_coverage.csv'
    with coverage_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric','value'])
        writer.writerows([('expected_scenes',expected_scenes),('evaluated_scenes',len(rows)),
                          ('keyframes',sum(r['keyframe_count'] for r in rows)),
                          ('a_max',args.a_max),('safety_margin',args.safety_margin),
                          ('warning_time',args.warning_time),('camera','CAM_FRONT'),
                          ('visibility','BoxVisibility.ANY + valid clipped bbox')])
    for m in METRICS:
        print(f'{m:26s}: {totals[f"all_{m}"]:,}')
    for path in (summary_path, per_scene_path, coverage_path):
        print(f'Saved: {path}')


def main():
    args = parse_args()
    rows, expected = count_scenes(args)
    write_outputs(args, rows, expected)


if __name__ == '__main__':
    main()
