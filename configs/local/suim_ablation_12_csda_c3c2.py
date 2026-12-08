_base_ = '../segformer/segformer_mit-b0_suim_boundary_residual_aspp_csda_c3c2.py'
custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        by_epoch=False,
        filename_tmpl='recovery_iter_{}.pth',
        interval=500,
        max_keep_ckpts=2,
        out_dir='./total_train/suim_ablation_12_csda_c3c2/recovery',
        save_best=None,
        save_last=True,
        save_optimizer=True,
        save_param_scheduler=True,
        type='CheckpointHook'),
]
custom_imports = dict(
    allow_failed_imports=False,
    imports=[
        'tools.my_tools.validation_history_hook',
    ])
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=10000,
        max_keep_ckpts=-1,
        rule='greater',
        save_best='mIoU',
        save_last=True,
        save_optimizer=True,
        save_param_scheduler=True,
        type='CheckpointHook'),
    logger=dict(interval=1))
env_cfg = dict(
    dist_cfg=dict(backend='gloo'),
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0))
load_from = None
model = dict(
    auxiliary_head=dict(
        loss_decode=dict(
            loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=True)),
    backbone=dict(
        init_cfg=dict(
            checkpoint='checkpoints/mit_b0_20220624-7e0fe6dd.pth',
            type='Pretrained')))
optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ), lr=6e-05, type='AdamW', weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(
            head=dict(lr_mult=10.0),
            norm=dict(decay_mult=0.0),
            pos_block=dict(decay_mult=0.0))),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0, by_epoch=False, end=1500, start_factor=1e-06,
        type='LinearLR'),
    dict(
        begin=1500,
        by_epoch=False,
        end=160000,
        eta_min=0.0,
        power=1.0,
        type='PolyLR'),
]
randomness = dict(deterministic=False, seed=1928516841)
resume = False
train_cfg = dict(
    max_iters=160000, type='IterBasedTrainLoop', val_interval=10000)
train_dataloader = dict(batch_size=4, num_workers=4)
work_dir = './total_train/suim_ablation_12_csda_c3c2'
