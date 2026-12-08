_base_ = '../local/baseline_useg_16val.py'
custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        by_epoch=False,
        filename_tmpl='recovery_iter_{}.pth',
        interval=500,
        max_keep_ckpts=2,
        out_dir='./total_train/useg_compare_suimnet_vgg/recovery',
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
        'tools.my_tools.paper_comparison_models',
    ])
model = dict(
    _delete_=True,
    backbone=dict(
        kind='suimnet_vgg',
        num_classes=5,
        pretrained='checkpoints/comparisons/vgg16-397923af.pth',
        type='PaperWholeNetwork',
        with_cp=True),
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_val=0,
        seg_pad_val=255,
        size=(
            480,
            640,
        ),
        std=[
            58.395,
            57.12,
            57.375,
        ],
        test_cfg=dict(size_divisor=32),
        type='SegDataPreProcessor'),
    decode_head=dict(
        align_corners=False,
        channels=5,
        dropout_ratio=-1,
        in_channels=5,
        in_index=0,
        loss_decode=dict(
            loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=False),
        num_classes=5,
        type='PaperLogitsHead'),
    pretrained=None,
    test_cfg=dict(mode='whole'),
    train_cfg=dict(),
    type='EncoderDecoder')
work_dir = './total_train/useg_compare_suimnet_vgg'
