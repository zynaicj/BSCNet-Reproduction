"""Joint full BSCNet training on DUT-USEG, initialized from ImageNet only."""
_base_ = './baseline_useg_16val.py'



model = dict(
    decode_head=dict(
        _delete_=True,
        type='SegformerResidualASPPSGPCFHead',
        in_channels=[32, 64, 160, 256], in_index=[0, 1, 2, 3],
        channels=256, num_classes=5, dropout_ratio=0.1,
        norm_cfg=dict(type='SyncBN', requires_grad=True), align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        aspp_channels=128, dilations=(1, 6, 12, 18), aspp_init_gamma=0.0,
        sg_channels=256, sg_mid_channels=128, sg_init_gamma=0.0,
        sg_fuse_stages=('c4_c3', 'c3_c2'), sg_sim_type='spatial'),
    auxiliary_head=dict(
        _delete_=True, type='BoundaryHead', in_channels=[32, 64],
        in_index=[0, 1], channels=64, num_classes=1,
        loss_decode=dict(type='BoundaryLoss', loss_weight=20.0)))
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='LoadBoundaryMask'),
    dict(type='RandomResize', scale=(853, 480), ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=(480, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
load_from = None
resume = False
work_dir = './total_train/bscnet_useg_from_imagenet'
custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        type='CheckpointHook', by_epoch=False, interval=500,
        out_dir='./total_train/bscnet_useg_from_imagenet/recovery',
        filename_tmpl='recovery_iter_{}.pth', max_keep_ckpts=2,
        save_last=True, save_best=None,
        save_optimizer=True, save_param_scheduler=True),
]
