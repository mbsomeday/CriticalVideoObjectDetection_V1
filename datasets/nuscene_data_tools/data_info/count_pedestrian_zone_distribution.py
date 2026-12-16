#!/usr/bin/env python3
"""Count pedestrian-instance zone frame distributions in nuScenes CAM_FRONT.

Uses the same devkit visibility, clipped GT projection, backward-difference
speed and distance thresholds as evaluate_detection_metrics.py (vertical version).
No angle filtering, no model predictions or original image files required.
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
    parser.add_argument('--output', type=Path, default=Path('../dataset_info_aa'))
    parser.add_argument('--a_max', type=float, default=7.0)
    parser.add_argument('--safety_margin', type=float, default=2.0)
    parser.add_argument('--warning_time', type=float, default=7.0)
    parser.add_argument('--warning_bin_size', type=int, default=2)
    parser.add_argument('--danger_bin_size', type=int, default=1)
    parser.add_argument('--min_warning_frames', type=int, default=1)
    parser.add_argument('--allow_partial', action='store_true', help='Allow a subset of metadata scenes.')
    parser.add_argument('--plot_only', action='store_true', help='Read instance_zone_frames.csv from output; regenerate distribution CSV and figure without annotations/devkit.')
    args = parser.parse_args()
    if not (all(math.isfinite(x) for x in (args.a_max,args.safety_margin,args.warning_time))
            and args.a_max > 0 and args.safety_margin >= 0 and args.warning_time > 0
            and min(args.warning_bin_size,args.danger_bin_size,args.min_warning_frames) >= 1):
        parser.error('Invalid zone, bin or minimum warning parameters.')
    return args


def count_instances(args):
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
        for inst, counts in sorted(tracks.items()):
            if counts[2] == 0:
                continue
            rows.append({'scene':s,'instance_token':inst,
                         'case':'case1' if counts[3] else 'case2',
                         'safety_zone_frames':counts[1],
                         'warning_zone_frames':counts[2],
                         'danger_zone_frames':counts[3],
                         'total_visible_frames':sum(counts.values())})
    return rows


INSTANCE_FIELDS = ['scene','instance_token','case','safety_zone_frames',
                   'warning_zone_frames','danger_zone_frames','total_visible_frames']
DIST_FIELDS = ['case','zone','frame_bin','bin_start','bin_end','instance_count',
               'total_instances','percentage']


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved: {path}')


def read_instances(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        if not set(INSTANCE_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f'Unexpected instance CSV columns: {path}')
        rows = []
        seen = set()
        for row in reader:
            r = {k:row[k] for k in INSTANCE_FIELDS}
            for k in INSTANCE_FIELDS[3:]:
                r[k] = int(r[k])
            key = (r['scene'],r['instance_token'])
            if key in seen or min(r[k] for k in INSTANCE_FIELDS[3:]) < 0 or r['warning_zone_frames'] < 1:
                raise ValueError(f'Invalid instance row: {r}')
            seen.add(key)
            if r['case'] != ('case1' if r['danger_zone_frames'] else 'case2') or r['total_visible_frames'] != sum(r[k] for k in INSTANCE_FIELDS[3:6]):
                raise ValueError(f'Inconsistent instance row: {r}')
            rows.append(r)
    return rows


def distribution(rows, warning_bin_size=2, danger_bin_size=1, min_warning_frames=1):
    selected = [r for r in rows if r['warning_zone_frames'] >= min_warning_frames]
    by_case = {c:[r for r in selected if r['case']==c] for c in ('case1','case2')}
    # Use common warning bins so the two cases are directly comparable.
    max_warning = max((r['warning_zone_frames'] for r in selected),default=1)
    warning_bins = [(lo,lo+warning_bin_size-1) for lo in range(1,max_warning+1,warning_bin_size)]
    max_danger = max((r['danger_zone_frames'] for r in selected if r['case']=='case1'),default=1)
    danger_bins = [(lo,lo+danger_bin_size-1) for lo in range(1,max_danger+1,danger_bin_size)]
    result = []
    for case, group in by_case.items():
        for zone, bins in [('warning',warning_bins),('danger',danger_bins if case=='case1' else [(0,0)])]:
            counts = Counter(r[f'{zone}_zone_frames'] for r in group)
            n = len(group)
            for lo,hi in bins:
                count = sum(counts[k] for k in range(lo,hi+1))
                result.append({'case':case,'zone':zone,'frame_bin':str(lo) if lo==hi else f'{lo}-{hi}',
                               'bin_start':lo,'bin_end':hi,'instance_count':count,'total_instances':n,
                               'percentage':100*count/n if n else None})
    return result


def plot_distribution(rows, output, min_warning_frames):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    panels = [(c,z) for c in ('case1','case2') for z in ('warning','danger')]
    max_bins = max(sum(r['case']==c and r['zone']==z for r in rows) for c,z in panels)
    fig, axes = plt.subplots(4,1,figsize=(max(11, min(30, max_bins*0.68)),12),layout='constrained')
    fig.suptitle(f'Pedestrian-instance frame count distributions | nuScenes CAM_FRONT keyframes\nWarning frames ≥ {min_warning_frames}',fontsize=15,fontweight='bold')
    for ax,(case,zone) in zip(axes,panels):
        items = [r for r in rows if r['case']==case and r['zone']==zone]
        counts = [r['instance_count'] for r in items]
        labels = [r['frame_bin'] for r in items]
        n = items[0]['total_instances']
        x = np.arange(len(items))
        bars = ax.bar(x,counts,width=0.82)
        ax.set_title(f'Case {case[-1]} · {zone.capitalize()} zone (n = {n:,} instances)',loc='left',fontweight='bold')
        ax.set_ylabel('Instances')
        ax.set_xlabel('Number of frames per pedestrian instance')
        ax.set_xticks(x,labels,rotation=45 if len(labels)>25 else 0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=0.2)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0,max(1,max(counts,default=0))*1.28)
        if not n:
            ax.text(0.5,0.5,'No eligible instances',transform=ax.transAxes,ha='center',va='center')
            continue
        for bar,r in zip(bars,items):
            if r['instance_count']:
                ax.annotate(f"{r['instance_count']:,}\n({r['percentage']:.1f}%)",
                            (bar.get_x()+bar.get_width()/2,bar.get_height()),
                            xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=8)
    for extension in ('png','svg'):
        path = output/f'zone_frame_distribution.{extension}'
        fig.savefig(path,dpi=300,bbox_inches='tight')
        print(f'Saved: {path}')
    plt.close(fig)


def main():
    args = parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    instance_path = args.output/'instance_zone_frames.csv'
    if args.plot_only:
        instances = read_instances(instance_path)
    else:
        instances = count_instances(args)
        # Save all Case 1/2 instances; the minimum-warning filter is applied only to distributions.
        write_csv(instance_path,instances,INSTANCE_FIELDS)
    rows = distribution(instances,args.warning_bin_size,args.danger_bin_size,args.min_warning_frames)
    write_csv(args.output/'zone_frame_distribution.csv',rows,DIST_FIELDS)
    plot_distribution(rows,args.output,args.min_warning_frames)
    for case in ('case1','case2'):
        n = sum(r['case']==case and r['warning_zone_frames']>=args.min_warning_frames for r in instances)
        print(f'{case}: {n} eligible instances')


if __name__ == '__main__':
    main()
