"""Jointly train full BSCNet on SUIM from an ImageNet pretrained backbone."""
_base_ = '../segformer/segformer_mit-b0_suim_boundary_residual_aspp_sgpcf.py'

custom_imports = dict(
    imports=['tools.my_tools.validation_history_hook'],
    allow_failed_imports=False)
env_cfg = dict(
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='gloo'))

randomness = dict(seed=1928516841, deterministic=False)


load_from = None
resume = False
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
custom_hooks = [
    dict(type='ValidationHistoryHook'),


    dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=500,
        out_dir='./total_train/bscnet_suim_from_imagenet/recovery',
        filename_tmpl='recovery_iter_{}.pth',
        max_keep_ckpts=2,
        save_last=True,
        save_best=None,
        save_optimizer=True,
        save_param_scheduler=True),
]
work_dir = './total_train/bscnet_suim_from_imagenet'
