import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.utils.freq_fusion import FreqFusion


@MODELS.register_module()
class FFBoundaryHead(BaseDecodeHead):
    """Boundary Head with FreqFusion (CVPR 2024).

    Two fusion modes:
      - 'concat': cat(c1_enhanced, cascade_up) → Conv(2C→C)  (richer info)
      - 'add':    c1_enhanced + cascade_up                     (lighter)

    Args:
        fusion_mode (str): 'concat' or 'add'.
    """

    def __init__(self, fusion_mode='concat', **kwargs):
        super().__init__(
            input_transform='multiple_select',
            **kwargs
        )
        assert fusion_mode in ('concat', 'add')
        self.fusion_mode = fusion_mode

        C = self.channels
        N = len(self.in_channels)


        self.ch_adapters = nn.ModuleList([
            nn.Conv2d(ic, C, 1) for ic in self.in_channels
        ])






        self.ff_modules = nn.ModuleList()
        for k in range(N - 1):
            lr_ch = (N - 1 - k) * C
            self.ff_modules.append(
                FreqFusion(hr_channels=C, lr_channels=lr_ch,
                           compressed_channels=C)
            )


        if self.fusion_mode == 'concat':
            self.final_conv = ConvModule(
                in_channels=N * C, out_channels=C,
                kernel_size=3, padding=1
            )
        else:
            self.final_conv = nn.Identity()

    def forward(self, inputs):
        inputs = self._transform_inputs(inputs)


        feats = [adapter(inp) for adapter, inp in zip(self.ch_adapters, inputs)]



        lr_accum = feats[-1]
        cascade_ups = []


        for k in range(len(feats) - 2, -1, -1):
            hr = feats[k]
            ff = self.ff_modules[k]
            _, hr_out, lr_up = ff(hr_feat=hr, lr_feat=lr_accum)
            feats[k] = hr_out
            cascade_ups.append(lr_up)

            lr_accum = torch.cat([hr_out, lr_up], dim=1)


        all_feats = [feats[0]] + cascade_ups
        if self.fusion_mode == 'concat':
            x = torch.cat(all_feats, dim=1)
            x = self.final_conv(x)
        else:
            x = sum(all_feats)

        x = self.cls_seg(x)
        return x

    def loss_by_feat(self, seg_logits, batch_data_samples):
        gt_boundary = []
        for data_sample in batch_data_samples:
            boundary = data_sample.gt_boundary_map.data
            gt_boundary.append(boundary)

        gt_boundary = torch.stack(gt_boundary).float()

        seg_logits = F.interpolate(
            seg_logits,
            size=gt_boundary.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        loss_boundary = self.loss_decode(
            seg_logits,
            gt_boundary.squeeze(1)
        )

        return dict(loss_boundary=loss_boundary)
