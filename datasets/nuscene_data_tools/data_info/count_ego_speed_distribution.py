#!/usr/bin/env python3
"""Ego speed distributions at nuScenes CAM_FRONT keyframes."""
import argparse
import csv
import json
import math
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, Path as ZipPath
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def input_root(path, marker, stack):
    if path.is_dir():
        root = path
    elif path.is_file() and path.suffix.lower() == '.zip':
        root = ZipPath(stack.enter_context(ZipFile(path)))
    else:
        raise ValueError(f'Input directory or ZIP not found: {path}')
    def valid(p):
        return (p / marker).is_file() if marker else any(
            x.is_dir() and x.name.startswith('scene-') for x in p.iterdir())
    if valid(root):
        return root
    children = [p for p in root.iterdir() if p.is_dir() and valid(p)]
    if len(children) != 1:
        raise ValueError(f'Cannot identify annotation root: {path}')
    return children[0]


def read_json(path):
    with path.open('r', encoding='utf-8-sig') as f:
        return json.load(f)


def stream_array(path):
    """Stream a JSON array, without loading the 646 MB ego_pose table."""
    try:
        import ijson
    except ImportError:
        ijson = None
    if ijson is not None:
        with path.open('rb') as f:
            yield from ijson.items(f, 'item', use_float=True)
        return
    decoder = json.JSONDecoder()
    with path.open('r', encoding='utf-8-sig') as f:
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


def frame_rows(path):
    samples = read_json(path/'sample.json')
    tokens = {s['token'] for s in samples}
    front = {}
    for row in read_json(path/'sample_data.json'):
        if row['is_key_frame'] and 'CAM_FRONT' in row['filename'].replace('\\','/').split('/'):
            token = row['sample_token']
            if token in front:
                raise ValueError(f'Duplicate CAM_FRONT keyframe: {path}, {token}')
            front[token] = row
    if len(samples) != len(tokens) or set(front) != tokens:
        raise ValueError(f'CAM_FRONT keyframes do not match samples: {path}')
    return sorted(front.values(), key=lambda x:x['timestamp'])


def calculate_speeds(frames, poses):
    """Same horizontal backward difference as evaluate_detection_metrics.py."""
    xy = np.asarray([poses[f['ego_pose_token']] for f in frames], dtype=float)
    t = np.asarray([f['timestamp'] for f in frames], dtype=np.int64)
    dt = np.diff(t)/1e6
    if len(t)<2 or np.any(dt<=0) or not np.isfinite(xy).all():
        raise ValueError('Invalid keyframe timestamps or ego positions')
    distance = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    v = np.empty(len(t)); v[1:] = distance/dt; v[0] = v[1]
    if not np.isfinite(v).all(): raise ValueError('Non-finite speed')
    return xy,t,v,np.r_[dt[0],dt],np.r_[distance[0],distance]


def write_csv(path, fields, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def bin_edges(max_speed, step):
    n=math.floor(max_speed/step)+1
    if n>1000: raise ValueError('Too many bins; increase bin_size or inspect speed outliers')
    edges=np.arange(n+1,dtype=float)*step
    if edges[-1]<=max_speed: edges=np.r_[edges,edges[-1]+step]
    return edges


def distribution_rows(scene, counts, edges):
    total=int(counts.sum())
    for i,c in enumerate(counts):
        yield dict(scene=scene,speed_bin_kmh=f'[{edges[i]:g}, {edges[i+1]:g})',
                   bin_start_kmh=edges[i],bin_end_kmh=edges[i+1],keyframe_count=int(c),
                   total_keyframes=total,percentage=100*int(c)/total)


def save_histogram(counts, edges, title, output):
    n=int(counts.sum())
    fig,ax=plt.subplots(figsize=(max(10,len(counts)*.75),5.2))
    bars=ax.bar(edges[:-1],counts,width=np.diff(edges),align='edge',edgecolor='white',linewidth=.8)
    ax.bar_label(bars,labels=[f'{c:,}\n({100*c/n:.1f}%)' if c else '' for c in counts],padding=4,fontsize=8)
    ax.set_ylim(0,max(1,int(counts.max()))*1.25)
    ax.set_xlim(edges[0],edges[-1]); ax.set_xticks(edges)
    if len(edges)>20: ax.tick_params(axis='x',labelrotation=45)
    ax.set_xlabel('Ego vehicle speed (km/h)'); ax.set_ylabel('Number of keyframes')
    ax.set_title(title); ax.grid(axis='y',alpha=.22); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(output.with_suffix('.png'),dpi=300)
    fig.savefig(output.with_suffix('.svg')); plt.close(fig)


def save_heatmap(names, counts, edges, output):
    ratios=100*counts/counts.sum(axis=1,keepdims=True)
    fig,ax=plt.subplots(figsize=(max(10,len(edges)*.55),9))
    im=ax.imshow(ratios,aspect='auto',interpolation='nearest',vmin=0,vmax=100)
    ax.set_xticks(range(len(edges)-1),[f'{a:g}–{b:g}' for a,b in zip(edges[:-1],edges[1:])],rotation=45,ha='right')
    ids=np.unique(np.linspace(0,len(names)-1,min(18,len(names)),dtype=int))
    ax.set_yticks(ids,[names[i] for i in ids])
    ax.set_xlabel('Ego vehicle speed bin (km/h)'); ax.set_ylabel('Scene')
    ax.set_title(f'Scene-level speed distributions — {len(names)} scenes')
    fig.colorbar(im,ax=ax,label='Percentage of keyframes within scene (%)')
    fig.tight_layout(); fig.savefig(output,dpi=300); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anno_split',type=Path,default=r'E:\Dataset\nuScenes\data\sets\nuscenes_full\metadata\anno_split')
    parser.add_argument('--meta_anno',type=Path,default=r'E:\Dataset\nuScenes\data\sets\nuscenes_full\metadata\v1.0-trainval')
    parser.add_argument('--output',type=Path,default=Path('../ego_speed_distribution'))
    parser.add_argument('--bin_size',type=float,default=5.0,help='Speed bin width in km/h')
    parser.add_argument('--allow_partial',action='store_true',help='Allow missing scene directories')
    parser.add_argument('--scene',nargs='+',help='Optional explicit scene names')
    parser.add_argument('--plot_each_scene',action='store_true',help='Also generate a histogram per scene')
    args=parser.parse_args()
    if not math.isfinite(args.bin_size) or args.bin_size<=0: parser.error('bin_size must be positive and finite')
    with ExitStack() as stack:
        anno=input_root(args.anno_split,None,stack)
        meta=input_root(args.meta_anno,'scene.json',stack)
        scene_meta={s['name']:s for s in read_json(meta/'scene.json')}
        wanted=set(args.scene) if args.scene else set(scene_meta)
        if wanted-scene_meta.keys(): raise ValueError(f'Unknown scene names: {sorted(wanted-scene_meta.keys())}')
        available={p.name:p for p in anno.iterdir() if p.is_dir() and (p/'sample.json').is_file() and (p/'sample_data.json').is_file()}
        missing=wanted-available.keys()
        if missing and not args.allow_partial: raise ValueError(f'{len(missing)} requested scenes missing: {sorted(missing)[:10]}')
        if missing: print(f'Warning: {len(missing)} requested scenes missing',flush=True)
        names=sorted(wanted & available.keys())
        if not names: raise ValueError('No matching scenes')
        frames_by_scene={}
        for i,name in enumerate(names,1):
            frames=frame_rows(available[name])
            if len(frames)!=scene_meta[name]['nbr_samples']: raise ValueError(f'Keyframe count differs from scene metadata: {name}')
            frames_by_scene[name]=frames
            if i%100==0 or i==len(names): print(f'Loaded keyframes: {i}/{len(names)} scenes',flush=True)
        needed={f['ego_pose_token'] for frames in frames_by_scene.values() for f in frames}
        poses={}
        print(f'Loading {len(needed):,} required ego poses...',flush=True)
        for p in stream_array(meta/'ego_pose.json'):
            if p['token'] in needed:
                poses[p['token']]=p['translation'][:2]
                if len(poses)==len(needed): break
        if len(poses)!=len(needed): raise ValueError(f'Missing {len(needed)-len(poses)} ego poses')
    args.output.mkdir(parents=True,exist_ok=True)
    frame_fields=['scene','frame_idx','sample_token','sample_data_token','ego_pose_token','timestamp_us','ego_x_m','ego_y_m','interval_s','interval_distance_m','speed_mps','speed_kmh','speed_interval']
    frame_data=[]; summary=[]; speed_by_scene={}
    for name in names:
        frames=frames_by_scene[name]
        xy,t,v,dt,distance=calculate_speeds(frames,poses)
        kmh=v*3.6; speed_by_scene[name]=kmh
        for i,f in enumerate(frames):
            frame_data.append(dict(zip(frame_fields,[name,i,f['sample_token'],f['token'],f['ego_pose_token'],int(t[i]),*xy[i],dt[i],distance[i],v[i],kmh[i],'forward' if i==0 else 'backward'])))
        summary.append(dict(scene=name,keyframe_count=len(v),duration_s=(t[-1]-t[0])/1e6,
                            min_speed_kmh=float(kmh.min()),max_speed_kmh=float(kmh.max()),
                            mean_speed_kmh=float(kmh.mean()),median_speed_kmh=float(np.median(kmh)),
                            std_speed_kmh=float(kmh.std()),p95_speed_kmh=float(np.percentile(kmh,95))))
    write_csv(args.output/'ego_speed_per_frame.csv',frame_fields,frame_data)
    write_csv(args.output/'ego_speed_per_scene.csv',list(summary[0]),summary)
    all_speeds=np.concatenate(list(speed_by_scene.values()))
    edges=bin_edges(float(all_speeds.max()),args.bin_size)
    counts=np.asarray([np.histogram(speed_by_scene[name],bins=edges)[0] for name in names])
    if not np.array_equal(counts.sum(axis=1),[len(speed_by_scene[n]) for n in names]): raise AssertionError('Histogram omitted keyframes')
    totals=counts.sum(axis=0)
    fields=['scene','speed_bin_kmh','bin_start_kmh','bin_end_kmh','keyframe_count','total_keyframes','percentage']
    write_csv(args.output/'ego_speed_distribution.csv',fields,distribution_rows('all',totals,edges))
    write_csv(args.output/'ego_speed_distribution_per_scene.csv',fields,(row for name,c in zip(names,counts) for row in distribution_rows(name,c,edges)))
    save_histogram(totals,edges,f'Ego vehicle speed distribution — nuScenes ({len(names)} scenes, CAM_FRONT keyframes)',args.output/'ego_speed_distribution')
    save_heatmap(names,counts,edges,args.output/'ego_speed_distribution_per_scene.png')
    if args.plot_each_scene:
        out=args.output/'scene_plots'; out.mkdir(exist_ok=True)
        for name,c in zip(names,counts): save_histogram(c,edges,f'Ego vehicle speed distribution — {name}',out/name)
    print(f'Finished: {len(names)} scenes, {len(all_speeds):,} keyframes; maximum {all_speeds.max():.2f} km/h',flush=True)
    print(f'Output: {args.output.resolve()}',flush=True)


if __name__=='__main__':
    main()
