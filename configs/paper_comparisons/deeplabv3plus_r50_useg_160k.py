_base_ = '../local/baseline_useg_16val.py'
custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        by_epoch=False,
        filename_tmpl='recovery_iter_{}.pth',
        interval=500,
        max_keep_ckpts=2,
        out_dir='./total_train/useg_compare_deeplabv3plus_r50/recovery',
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
    auxiliary_head=dict(
        align_corners=False,
        channels=256,
        concat_input=False,
        dropout_ratio=0.1,
        in_channels=1024,
        in_index=2,
        loss_decode=dict(
            loss_weight=0.4, type='CrossEntropyLoss', use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='BN'),
        num_classes=5,
        num_convs=1,
        type='FCNHead'),
    backbone=dict(
        contract_dilation=True,
        depth=50,
        dilations=(
            1,
            1,
            2,
            4,
        ),
        norm_cfg=dict(requires_grad=True, type='BN'),
        norm_eval=False,
        num_stages=4,
        out_indices=(
            0,
            1,
            2,
            3,
        ),
        strides=(
            1,
            2,
            1,
            1,
        ),
        style='pytorch',
        type='ResNetV1c',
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
        type='SegDataPreProcessor'),
    decode_head=dict(
        align_corners=False,
        c1_channels=48,
        c1_in_channels=256,
        channels=512,
        dilations=(
            1,
            12,
            24,
            36,
        ),
        dropout_ratio=0.1,
        in_channels=2048,
        in_index=3,
        loss_decode=dict(
            loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='BN'),
        num_classes=5,
        type='DepthwiseSeparableASPPHead'),
    pretrained='checkpoints/comparisons/resnet50_v1c-2cccc1ad.pth',
    test_cfg=dict(mode='whole'),
    train_cfg=dict(),
    type='EncoderDecoder')
work_dir = './total_train/useg_compare_deeplabv3plus_r50'
