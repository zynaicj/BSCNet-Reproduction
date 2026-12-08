"""Collect per-class scores from validation logs and checkpoint records."""

import csv
import mmap
from pathlib import Path
import re


CLASSES = dict(zip(
    ('background', 'human_diver', 'aquatic_plants', 'wrecks_ruins',
     'robots', 'reefs', 'fish', 'sea_floor'),
    ('BW', 'HD', 'PF', 'WR', 'RO', 'RI', 'FV', 'SR'),
))
DUT_CLASSES = {name: name for name in ('background', 'holothurian', 'echinus', 'scallop', 'starfish')}
TOTALS = ('mIoU', 'mAcc', 'aAcc')
TABLE_MARKER = b'per class results:'
CLASS_ROW = re.compile(rb'^\|\s*([a-z_]+)\s*\|\s*(\d+(?:\.\d+)?)\s*\|', re.MULTILINE)
SAVED = re.compile(rb'Saved validation (\d+) and retained checkpoint (iter_\d+\.pth)')
SCORES = re.compile(rb'\b(mIoU|mAcc|aAcc):\s*(\d+(?:\.\d+)?)')
VAL_LINE = re.compile(rb'^([^\r\n]+?) - .*?Iter\(val\)\s*\[(\d+)/(\d+)\].*mIoU:[^\r\n]*', re.MULTILINE)


def logged_rows(log, classes=CLASSES):
    if not log.stat().st_size:
        return
    with log.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = data.find(TABLE_MARKER)
        while start >= 0:
            body_start = start + len(TABLE_MARKER)
            next_start = data.find(TABLE_MARKER, body_start)
            end = min(body_start + 4096, len(data) if next_start < 0 else next_start)
            block = data[body_start:end]
            start = next_start
            saved = SAVED.search(block)
            if not saved:
                continue
            block = block[:saved.start()]
            aggregate = VAL_LINE.search(block)
            if not aggregate or aggregate[2] != aggregate[3]:
                continue
            raw = {name.decode('ascii'): float(score) for name, score in CLASS_ROW.findall(block[:aggregate.start()])}
            if set(raw) != set(classes):
                continue
            metrics = {name.decode('ascii'): float(score) for name, score in SCORES.findall(aggregate[0])}
            if set(metrics) != set(TOTALS):
                continue

            if not all(0 <= value <= 100 for value in raw.values()):
                continue
            if abs(sum(raw.values()) / len(classes) - metrics['mIoU']) > 0.010001:
                continue
            yield dict(iter=int(saved[1]), **{col: raw[name] for name, col in classes.items()},
                       **metrics, checkpoint=saved[2].decode('ascii'),
                       log=str(log), validation_time=aggregate[1].decode('utf-8', errors='replace'))


def same_validation(a, b):
    return a['checkpoint'] == b['checkpoint'] and all(a[key] == b[key] for key in TOTALS)


def collect_class_iou(directory, validations, classes=CLASSES):
    """Save matched observations and report iterations still missing their class table."""
    if not validations:
        return [], []
    source = directory / 'validation_results.csv'
    destination = directory / 'class_iou_results.csv'
    columns = tuple(classes.values())
    expected = {row['iter']: row for row in validations}
    rows = {}
    if destination.exists() and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        with destination.open(encoding='utf-8-sig') as stream:
            for record in csv.DictReader(stream):
                row = dict(record, iter=int(record['iter']),
                           **{key: float(record[key]) for key in (*columns, *TOTALS)})
                step = row['iter']
                if step in expected and same_validation(row, expected[step]):
                    rows[step] = row
    if rows.keys() != expected.keys():
        archive = directory / 'attempt_history'
        logs = sorted(archive.rglob('*stdout.log')) + sorted(directory.glob('*stdout.log'))
        for log in logs:
            for row in logged_rows(log, classes):
                step = row['iter']
                if step in expected and same_validation(row, expected[step]):
                    rows[step] = row
        if rows:
            temporary = destination.with_suffix('.csv.tmp')
            with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=(
                    'iter', *columns, *TOTALS, 'checkpoint', 'log', 'validation_time'))
                writer.writeheader()
                writer.writerows(rows[step] for step in sorted(rows))
            temporary.replace(destination)
    return [rows[step] for step in sorted(rows)], sorted(expected.keys() - rows.keys())


def comparison_results(directory, jobs, validations, dataset='SUIM'):
    """Select the paper's two controls and the best completed comparison runs."""
    control_note = 'SegFormer-B0 和 BSCNet 沿用论文选定迭代。'
    if dataset == 'DUT-USEG':
        classes = DUT_CLASSES
        repeat = 'bscnet_useg_from_imagenet_rerun01'
        if validations.get(repeat):
            bscnet = (repeat, 'BSCNet（重跑01）', None)
            control_note = 'SegFormer-B0 沿用论文选定迭代，BSCNet 重跑取最高 mIoU。'
        else:
            bscnet = ('bscnet_useg_from_imagenet', 'BSCNet', 160000)
        controls = [('baseline_useg_16val', 'SegFormer-B0', 30000), bscnet]
    else:
        classes = CLASSES
        controls = [('baseline_suim_16val', 'SegFormer-B0', 50000),
                    ('bscnet_suim_from_imagenet', 'BSCNet', 130000)]
    comparisons = [(job['name'], job['title'].removeprefix(dataset + ' · ')
                    .removesuffix(' 对比实验结果'), None) for job in jobs]
    reports, missing = [], {}
    for folder, name, fixed_step in [*comparisons, *controls]:
        rows, absent = collect_class_iou(directory / folder, validations.get(folder, []), classes)
        if absent:
            missing[folder] = absent
        selected = None
        if fixed_step is not None:
            selected = next((row for row in rows if row['iter'] == fixed_step), None)
        elif [row['iter'] for row in rows] == list(range(10000, 160001, 10000)):
            selected = max(rows, key=lambda row: row['mIoU'])
        reports.append(dict(name=name, rows=rows, selected=selected))
    return dict(columns=tuple(classes.values()), reports=reports, controlNote=control_note), missing
