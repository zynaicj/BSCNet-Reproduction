"""Save validation metrics alongside the retained iteration checkpoints."""
import csv
import json
from pathlib import Path

from mmengine.dist import master_only
from mmengine.hooks import Hook
from mmseg.registry import HOOKS


@HOOKS.register_module()
class ValidationHistoryHook(Hook):
    priority = 'LOW'

    @master_only
    def after_val_epoch(self, runner, metrics=None):
        root = Path(runner.work_dir)
        iteration = runner.iter
        checkpoint = root / f'iter_{iteration}.pth'
        if not checkpoint.is_file():
            raise RuntimeError(f'Validation checkpoint is missing: {checkpoint}')
        record = dict(iter=iteration)
        record.update({key: float(metrics[key])
                       for key in ('mIoU', 'mAcc', 'aAcc')})
        record['checkpoint'] = checkpoint.name
        history = root / 'validation_results'
        history.mkdir(parents=True, exist_ok=True)
        destination = history / f'iter_{iteration}.json'
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary.replace(destination)



        rows = sorted(
            (json.loads(path.read_text(encoding='utf-8'))
             for path in history.glob('iter_*.json')),
            key=lambda row: row['iter'])
        temporary = root / 'validation_results.csv.tmp'
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=['iter', 'mIoU', 'mAcc', 'aAcc', 'checkpoint'])
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(root / 'validation_results.csv')
        runner.logger.info(
            'Saved validation %s and retained checkpoint %s',
            iteration, checkpoint.name)
