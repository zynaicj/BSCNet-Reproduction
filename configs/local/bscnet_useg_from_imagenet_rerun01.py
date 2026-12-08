"""Repeat the full DUT-USEG BSCNet experiment from ImageNet initialization."""
_base_ = './bscnet_useg_from_imagenet.py'

work_dir = './total_train/bscnet_useg_from_imagenet_rerun01'
load_from = None
resume = False

custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=500,
        out_dir=work_dir + '/recovery',
        filename_tmpl='recovery_iter_{}.pth',
        max_keep_ckpts=2,
        save_last=True,
        save_best=None,
        save_optimizer=True,
        save_param_scheduler=True),
]
