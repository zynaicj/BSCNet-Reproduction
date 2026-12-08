"""Repeat full SUIM BSCNet after all ablations, before paper comparisons."""
_base_ = './bscnet_suim_from_imagenet.py'



load_from = None
resume = False
work_dir = './total_train/bscnet_suim_from_imagenet_rerun01'

custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=500,
        out_dir='./total_train/bscnet_suim_from_imagenet_rerun01/recovery',
        filename_tmpl='recovery_iter_{}.pth',
        max_keep_ckpts=2,
        save_last=True,
        save_best=None,
        save_optimizer=True,
        save_param_scheduler=True),
]
