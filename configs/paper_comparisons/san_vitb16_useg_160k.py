_base_ = '../local/baseline_useg_16val.py'
custom_hooks = [
    dict(type='ValidationHistoryHook'),
    dict(
        by_epoch=False,
        filename_tmpl='recovery_iter_{}.pth',
        interval=500,
        max_keep_ckpts=2,
        out_dir='./total_train/useg_compare_san_vitb16/recovery',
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
    asymetric_input=True,
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            122.7709,
            116.746,
            104.0937,
        ],
        pad_val=0,
        seg_pad_val=255,
        size_divisor=32,
        std=[
            68.5005,
            66.6322,
            70.3232,
        ],
        test_cfg=dict(size_divisor=32),
        type='SegDataPreProcessor'),
    decode_head=dict(
        align_corners=False,
        deep_supervision_idxs=[
            7,
        ],
        loss_decode=[
            dict(
                class_weight=[
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.1,
                ],
                loss_name='loss_cls_ce',
                loss_weight=2.0,
                type='CrossEntropyLoss'),
            dict(
                loss_name='loss_mask_ce',
                loss_weight=5.0,
                type='CrossEntropyLoss',
                use_sigmoid=True),
            dict(
                eps=1,
                ignore_index=None,
                loss_name='loss_mask_dice',
                loss_weight=5.0,
                naive_dice=True,
                type='DiceLoss'),
        ],
        maskgen_cfg=dict(
            act_cfg=dict(type='QuickGELU'),
            cross_attn=False,
            embed_dims=768,
            final_norm=True,
            frozen_exclude=[],
            mlp_ratio=4,
            norm_cfg=dict(eps=1e-05, type='LN'),
            num_heads=12,
            num_layers=3,
            out_dims=512,
            qkv_bias=True,
            sos_token_format='cls_token',
            sos_token_num=100),
        num_classes=5,
        san_cfg=dict(
            cfg_decoder=dict(
                embed_channels=256,
                mlp_channels=256,
                num_heads=12,
                num_layers=1,
                num_mlp=3,
                rescale=True),
            cfg_encoder=dict(mlp_ratio=4, num_encode_layer=8, num_heads=6),
            clip_channels=768,
            embed_dims=240,
            fusion_index=[
                0,
                1,
                2,
                3,
            ],
            in_channels=3,
            norm_cfg=dict(eps=1e-06, type='LN'),
            num_queries=100,
            patch_bias=True,
            patch_size=16),
        train_cfg=dict(
            assigner=dict(
                match_costs=[
                    dict(type='ClassificationCost', weight=2.0),
                    dict(
                        type='CrossEntropyLossCost',
                        use_sigmoid=True,
                        weight=5.0),
                    dict(eps=1.0, pred_act=True, type='DiceCost', weight=5.0),
                ],
                type='HungarianAssigner'),
            importance_sample_ratio=0.75,
            num_points=12544,
            oversample_ratio=3.0),
        type='SideAdapterCLIPHead'),
    encoder_resolution=0.5,
    image_encoder=dict(
        act_cfg=dict(type='QuickGELU'),
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        drop_rate=0.0,
        embed_dims=768,
        frozen_exclude=[
            'pos_embed',
        ],
        img_size=(
            224,
            224,
        ),
        in_channels=3,
        interpolate_mode='bicubic',
        mlp_ratio=4,
        norm_cfg=dict(eps=1e-05, type='LN'),
        norm_eval=False,
        num_heads=12,
        num_layers=9,
        out_indices=(
            2,
            5,
            8,
        ),
        out_origin=True,
        output_cls_token=True,
        patch_bias=False,
        patch_pad=0,
        patch_size=16,
        pre_norm=True,
        qkv_bias=True,
        type='VisionTransformer',
        with_cls_token=True),
    pretrained=
    'checkpoints/comparisons/clip_vit-base-patch16-224_3rdparty-d08f8887.pth',
    test_cfg=dict(mode='whole'),
    text_encoder=dict(
        cache_feature=True,
        cat_bg=True,
        dataset_name=None,
        embed_dims=512,
        mlp_ratio=4,
        norm_cfg=dict(eps=1e-05, type='LN'),
        num_heads=8,
        num_layers=12,
        output_dims=512,
        templates='vild',
        type='CLIPTextEncoder',
        vocabulary=[
            'background water',
            'sea cucumber',
            'sea urchin',
            'scallop',
            'starfish',
        ]),
    train_cfg=dict(),
    type='MultimodalEncoderDecoder')
optim_wrapper = dict(
    _delete_=True,
    clip_grad=dict(max_norm=0.01, norm_type=2),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ), lr=0.0001, type='AdamW', weight_decay=0.0001),
    paramwise_cfg=dict(
        custom_keys=dict(
            norm=dict(decay_mult=0.0), pos_embed=dict(decay_mult=0.0))),
    type='OptimWrapper')
work_dir = './total_train/useg_compare_san_vitb16'
