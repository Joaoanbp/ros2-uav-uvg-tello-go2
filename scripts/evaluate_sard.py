#!/usr/bin/env python3
"""Audit SARD v1, optionally fine-tune on train/valid, then evaluate frozen weights on test."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'valid', 'test')


def digest(path):
    with path.open('rb') as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def audit(archive, work, dataset=None, verify=None):
    report = {'zip_sha256': digest(archive), 'splits': {}}
    hashes, groups, test = {}, {}, {}
    with ZipFile(archive) as z:
        for split in SPLITS:
            prefix = f'search-and-rescue/{split}/'
            images = {Path(f).stem: f for f in z.namelist() if f.startswith(prefix+'images/') and f.endswith('.jpg')}
            labels = {Path(f).stem: f for f in z.namelist() if f.startswith(prefix+'labels/') and f.endswith('.txt')}
            if not images or images.keys() != labels.keys():
                raise ValueError(f'{split}: missing images or unmatched labels')
            groups[split] = {name.split('.rf.')[0] for name in images}
            hashes[split] = set()
            sizes, counts = [], Counter()
            duplicates = outside = border = 0
            for name, filename in images.items():
                raw = z.read(filename)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (640, 640):
                    raise ValueError(f'{filename}: expected a readable 640x640 image')
                hashes[split].add(sha256(image).digest())
                text = z.read(labels[name]).decode()
                boxes = []
                for line in text.splitlines():
                    cls, x, y, w, h = map(float, line.split())
                    if not (cls == 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        raise ValueError(f'{filename}: invalid annotation')
                    box = (x-w/2, y-h/2, x+w/2, y+h/2)
                    outside += min(box) < -1e-6 or max(box) > 1+1e-6
                    border += min(box) <= 1/640 or max(box) >= 639/640
                    boxes.append(box)
                    sizes.append((640*w, 640*h))
                duplicates += len(boxes) - len(set(boxes))
                counts[len(boxes)] += 1
                if dataset is not None:
                    for kind, suffix, content in [('images', '.jpg', raw), ('labels', '.txt', text.encode())]:
                        path = dataset / split / kind / (name + suffix)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(content)
                if verify and split in ('train','valid'):
                    base = verify / split
                    if ((base / 'images' / (name + '.jpg')).read_bytes() != raw
                            or (base / 'labels' / (name + '.txt')).read_text() != text):
                        raise ValueError(f'Training data differ from ZIP: {filename}')
                if split == 'test':
                    test[name] = np.array(boxes).reshape(-1, 4)*640
                    (work / 'images' / f'{name}.jpg').write_bytes(raw)
                    (work / 'labels' / f'{name}.txt').write_text(text)
            wh = np.array(sizes)
            area = wh.prod(axis=1)
            report['splits'][split] = dict(images=len(images), groups=len(groups[split]), boxes=len(sizes),
                empty=counts[0], histogram=dict(counts), repeated_pixels=len(images)-len(hashes[split]),
                duplicate_boxes=duplicates, outside=outside, border=border,
                width_height_p10_p50_p90=np.percentile(wh, [10, 50, 90], axis=0).tolist(),
                area_bins=np.histogram(area, [0, 32**2, 96**2, np.inf])[0].tolist())
    report['overlaps'] = {a+'-'+b: dict(pixels=len(hashes[a] & hashes[b]), groups=len(groups[a] & groups[b]))
                          for a, b in combinations(SPLITS, 2)}
    return report, test


def fixed_metrics(test, detections):
    """One-to-one matching in descending confidence order at IoU >= 0.5."""
    total, hits = np.zeros(3, dtype=int), np.zeros(3, dtype=int)
    false_positives = empty_with_detection = 0
    for name, boxes in test.items():
        area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        bins = np.searchsorted([32**2, 96**2], area, side='right')
        total += np.bincount(bins, minlength=3)
        used = np.zeros(len(boxes), dtype=bool)
        preds = sorted(detections.get(name, []), key=lambda p: -p['score'])
        empty_with_detection += not len(boxes) and any(p['score'] >= .25 for p in preds)
        for pred in preds:
            if pred['score'] < .25:
                break
            x, y, w, h = pred['bbox']
            overlap = np.minimum(boxes[:, 2:], [x+w, y+h]) - np.maximum(boxes[:, :2], [x, y])
            inter = np.maximum(overlap, 0).prod(axis=1)
            iou = inter / (area + w*h - inter)
            iou[used] = 0
            if iou.size and iou.max() >= .5:
                idx = iou.argmax()
                used[idx] = True
                hits[bins[idx]] += 1
            else:
                false_positives += 1
    return dict(confidence=.25, iou=.5, tp=int(hits.sum()), fp=false_positives, fn=int((total-hits).sum()),
                total_by_size=total.tolist(), tp_by_size=hits.tolist(), empty_with_detection=empty_with_detection)


def benchmark(work, test, weights, tile=False):
    import ultralytics
    import yaml

    config = work / 'data.yaml'
    config.write_text(yaml.safe_dump(dict(path=str(work), train='images', val='images', test='images', names=['human'])))
    model = ultralytics.YOLO(str(weights))
    if model.names[0] not in ('person', 'human'):
        raise ValueError('Expected person or human at index 0')
    result = model.val(data=str(config), split='test', classes=[0], imgsz=640, conf=.001, iou=.5,
                       tile=tile, tile_overlap=.2, batch=4, device='cpu', workers=0, plots=False, project=str(work), name='val',
                       save_json=True, exist_ok=True)
    predictions = defaultdict(list)
    saved = work / 'val/predictions.json'
    for pred in json.loads(saved.read_text()) if saved.exists() else []:
        if pred['image_id'] not in test:
            raise ValueError('Unknown prediction file')
        predictions[pred['image_id']].append(pred)
    if int(result.nt_per_class.sum()) != sum(map(len, test.values())):
        raise ValueError('Validation does not cover the full annotated split')
    return dict(tile=tile, weights=weights.name, sha256=digest(weights), ultralytics=ultralytics.__version__,
                map50=float(result.box.map50), map75=float(result.box.map75),
                map90=float(result.box.all_ap[:, 8].mean()) if len(result.box.all_ap) else 0., map50_95=float(result.box.map),
                fixed=fixed_metrics(test, predictions))


def train(dataset, weights, epochs, pilot, device):
    import ultralytics
    import yaml

    dataset = dataset.resolve()
    config = dict(path=str(dataset), names=['human'])
    rng = random.Random(2026)
    for key, split, limit in [('train', 'train', 512), ('val', 'valid', 192)]:
        images = sorted((dataset / split / 'images').glob('*.jpg'))
        if pilot:
            images = rng.sample(images, limit)
        listing = dataset / (('pilot-' if pilot else 'full-') + split + '.txt')
        listing.write_text(chr(10).join(map(str, images)) + chr(10))
        config[key] = str(listing)
    path = dataset / ('pilot.yaml' if pilot else 'full.yaml')
    path.write_text(yaml.safe_dump(config))
    model = ultralytics.YOLO(str(weights))
    model.train(data=str(path), epochs=epochs, imgsz=320 if pilot else 640,
                device=device, batch=8, workers=0, seed=2026, freeze=10 if pilot else 0,
                optimizer='AdamW', lr0=.001, warmup_epochs=1, close_mosaic=0,
                project=str(dataset / 'runs'), name=weights.stem+'-'+path.stem, plots=False)
    return Path(model.trainer.best)


def write_delta(reference, current, path):
    """A reusable LaTeX table for a single controlled before/after comparison."""
    def metrics(report):
        r = report.get('baseline', report)
        m = r['fixed']
        tp = m['tp']
        if (m['confidence'], m['iou'], tp + m['fn']) != (.25, .5, 732):
            raise ValueError('Expected SARD v1 at confidence 0.25 and IoU 0.50')
        return [tp/max(1,tp+m['fp']), tp/732, r['map50'], r['map90'], r['map50_95']]

    before, after = metrics(reference), metrics(current)
    lines = [r'\begin{tabular}{lrrr}', r'Métrica & Antes (\%) & Depois (\%) & Diferença (p.p.)\\ \hline']
    for label, a, b in zip(['Precisão','Revocação','mAP@50','mAP@90','mAP@50--95'], before, after):
        lines.append(label + f' & {100*a:.2f} & {100*b:.2f} & {100*(b-a):+.2f}'.replace('.', ',') + r'\\')
    lines.append(r'\end{tabular}')
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--weights', type=Path, help='Local COCO checkpoint for optional baseline')
    parser.add_argument('--prepare', type=Path, help='Export validated splits to a new directory')
    parser.add_argument('--train', type=Path, help='Train on an already prepared directory')
    parser.add_argument('--pilot', action='store_true', help='512 train, 192 validation, 320px and frozen backbone')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--tile', type=int, default=0, help='Ultralytics overlapping tiles in source pixels')
    parser.add_argument('--reference', type=Path, help='Previous SARD result JSON for a companion LaTeX delta table')
    parser.add_argument('--output', type=Path, help='Result JSON, separate from earlier runs')
    args = parser.parse_args()
    if not args.output:
        suffix = 'audit' if not args.weights else args.weights.stem
        if args.train:
            suffix += '-pilot' if args.pilot else '-full'
        if args.tile:
            suffix += f'-tile{args.tile}'
        args.output = ROOT/'artifacts'/f'sard-{suffix}.json'
    if args.reference and (not args.weights or args.reference.resolve() == args.output.resolve()):
        parser.error('--reference needs --weights and a distinct --output')
    if args.tile < 0 or args.tile > 640:
        parser.error('tile must be in [0,640]')
    if args.pilot and not args.train:
        parser.error('--pilot requires --train')
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/'images').mkdir()
        (work/'labels').mkdir()
        report, test = audit(args.zip, work, args.prepare, args.train)
        if args.train:
            if not args.weights or args.epochs < 1:
                parser.error('training requires --weights and positive --epochs')
            if any(v['pixels'] or v['groups'] for v in report['overlaps'].values()):
                parser.error('Overlapping splits, refusing to train')
            for key in ('train','valid'):
                if len(list((args.train/key/'images').glob('*.jpg'))) != report['splits'][key]['images']:
                    parser.error('Use --prepare before training on SARD')
            args.weights = train(args.train, args.weights.resolve(strict=True), args.epochs, args.pilot, args.device)
            report['training'] = dict(pilot=args.pilot, epochs=args.epochs, seed=2026, best=str(args.weights))
        print(json.dumps(report, indent=2), flush=True)
        if args.weights:
            report['baseline'] = benchmark(work, test, args.weights.resolve(strict=True), args.tile or False)
            print(json.dumps(report['baseline'], indent=2))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.reference:
        write_delta(json.loads(args.reference.read_text()), report, args.output.with_suffix('.tex'))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
