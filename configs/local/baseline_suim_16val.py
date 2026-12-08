"""SUIM SegFormer-B0 baseline: 16 validations and all 16 checkpoints."""
_base_ = '../segformer/segformer_mit-b0_suim.py'

custom_imports = dict(
    imports=['tools.my_tools.validation_history_hook'],
    allow_failed_imports=False)
env_cfg = dict(
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='gloo'))

randomness = dict(seed=1928516841, deterministic=False)
load_from = None
resume = False
model = dict(auxiliary_head=None)
train_cfg = dict(max_iters=160000, val_interval=10000)
default_hooks = dict(
    logger=dict(interval=1),
    checkpoint=dict(
        by_epoch=False,
        interval=10000,
        max_keep_ckpts=-1,
        save_last=True,
        save_optimizer=True,
        save_param_scheduler=True,
        save_best='mIoU',
        rule='greater'))
custom_hooks = [dict(type='ValidationHistoryHook')]
work_dir = './total_train/baseline_suim_16val'
