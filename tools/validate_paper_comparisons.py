"""Check comparison configs with real train and validation samples."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'total_train/comparisons/smoke'

def one(config, batch_size, device='cpu'):
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.optim import build_optim_wrapper
    from mmengine.logging import MMLogger
    import logging
    from mmseg.registry import MODELS,DATASETS
    from mmseg.utils import register_all_modules
    from mmseg.evaluation import IoUMetric
    torch.set_num_threads(4)
    register_all_modules()
    MMLogger.get_current_instance().setLevel(logging.ERROR)
    cfg=Config.fromfile(str(ROOT/config))
    torch.manual_seed(cfg.randomness.seed)
    splits = {'SUIMDataset': (1220, 305, 8), 'USEGDataset': (1338, 149, 5)}
    train_count, val_count, classes = splits[cfg.train_dataloader.dataset.type]
    model=MODELS.build(cfg.model)
    model.init_weights()
    model.to(device)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    optimizer=build_optim_wrapper(model,cfg.optim_wrapper)
    dataset=DATASETS.build(cfg.train_dataloader.dataset)
    assert len(dataset) == train_count
    assert len(dataset.metainfo['classes']) == classes
    batch=pseudo_collate([dataset[i] for i in range(batch_size)])
    model.train()
    batch=model.data_preprocessor(batch,training=True)
    assert tuple(batch['inputs'].shape)==(batch_size,3,480,640), batch['inputs'].shape
    before=next(p for p in model.parameters() if p.requires_grad)
    previous=before.detach().clone()
    start=time.time()
    losses=model.loss(batch['inputs'],batch['data_samples'])
    loss,log_vars=model.parse_losses(losses)
    assert torch.isfinite(loss),log_vars
    optimizer.update_params(loss)
    assert not torch.equal(previous,before), 'Optimizer did not update parameters'
    for name,parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    del batch,loss,losses,optimizer,previous
    gc.collect()
    model.eval()
    val=DATASETS.build(cfg.val_dataloader.dataset)
    assert len(val) == val_count
    assert val.metainfo['classes'] == dataset.metainfo['classes']
    batch=model.data_preprocessor(pseudo_collate([val[0]]),training=False)
    with torch.no_grad():
        prediction=model.predict(batch['inputs'],batch['data_samples'])
    assert prediction[0].pred_sem_seg.data.shape[-2:] == batch['data_samples'][0].gt_sem_seg.data.shape[-2:]
    assert prediction[0].seg_logits.data.shape[0] == classes
    assert torch.isfinite(prediction[0].seg_logits.data).all()
    metric=IoUMetric(iou_metrics=['mIoU'])
    metric.dataset_meta=val.metainfo
    metric.process(batch,[sample.to_dict() for sample in prediction])
    values=metric.compute_metrics(metric.results)
    name=Path(config).stem
    record=dict(config=config,passed=True,device=device,train_batch=batch_size,
                shape=[480,640],classes=classes,train_samples=len(dataset),val_samples=len(val),
                loss_values={k:float(v.detach()) if torch.is_tensor(v) else float(v) for k,v in log_vars.items()},
                validation_smoke_only=values,elapsed_seconds=round(time.time()-start,2),
                params=sum(p.numel() for p in model.parameters()),
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                loaded_pretrained_tensors=getattr(getattr(model,'backbone',None),'loaded_pretrained_tensors',None))
    if device=='cuda':
        record.update(gpu=torch.cuda.get_device_name(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    record['config_sha256']=hashlib.sha256((ROOT/config).read_bytes()).hexdigest()
    destination=OUT if device=='cpu' else OUT.parent/'gpu_preflight'
    destination.mkdir(exist_ok=True)
    (destination/(name+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASSED '+name,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--one')
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--only',nargs='*')
    args=parser.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.one:
        one(args.one,args.batch_size,args.device)
        return
    jobs=json.loads((ROOT/'total_train/comparisons/prepared_jobs.json').read_text(encoding='utf-8'))
    results=[]
    for job in jobs:
        if args.only and job['name'] not in args.only:
            continue
        name=Path(job['config']).stem
        log=OUT/(name+'.log')
        with log.open('w',encoding='utf-8') as output:
            result=subprocess.run([sys.executable,'-u',__file__,'--one',job['config'],'--batch-size',str(args.batch_size)],
                stdout=output,stderr=subprocess.STDOUT,cwd=ROOT)
        print(job['name'],result.returncode,flush=True)
        results.append(dict(name=job['name'],passed=result.returncode==0,log=str(log)))
    (OUT/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    if any(not result['passed'] for result in results):
        sys.exit(1)

if __name__=='__main__':
    main()
