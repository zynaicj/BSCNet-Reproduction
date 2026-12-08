"""Generate narrowly adapted copies; leave downloaded author sources intact."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'third_party/paper_comparisons'
DST = ROOT / 'tools/my_tools/paper_comparisons'

def main():
    DST.mkdir(parents=True, exist_ok=True)
    (DST / '__init__.py').write_text('', encoding='utf-8')
    uiss = DST / 'uissnet'
    uiss.mkdir(exist_ok=True)
    (uiss / '__init__.py').write_text('', encoding='utf-8')
    for name in ['UISS_Net.py', 'Auxiliary_net.py', 'GhostConv.py', 'resnet.py']:
        upstream = SRC / 'uissnet/nets' / name
        if not upstream.is_file():
            continue
        text = upstream.read_text(encoding='utf-8-sig')
        text = text.replace('from nets.', 'from .').replace('from  nets.', 'from .')
        (uiss / name).write_text(text, encoding='utf-8')
    text = (SRC / 'uwsegformer/mmseg/models/backbones/mix_transformer_e.py').read_text(encoding='utf-8-sig')
    text = text.replace('from mmcv.runner import load_checkpoint', 'from mmengine.runner import load_checkpoint')
    text = text.replace('from mmseg.models.builder import BACKBONES', '')
    text = text.replace('from mmseg.utils import get_root_logger', 'from mmengine.logging import MMLogger\nget_root_logger = MMLogger.get_current_instance')
    text = text.replace('@BACKBONES.register_module()', '')
    text = text.replace('self.full_h = img_size[0]', 'self.full_h = int(img_size[0])')
    text = text.replace('self.full_w = img_size[1]', 'self.full_w = int(img_size[1])')

    (DST / 'uw_backbone.py').write_text(text, encoding='utf-8')
    text = (SRC / 'uwsegformer/mmseg/models/decode_heads/segformer_head.py').read_text(encoding='utf-8-sig')

    text = text[:text.index('@HEADS.register_module()\nclass SegFormerHead')]
    text = text.replace('from mmseg.ops import resize', 'from mmseg.models.utils import resize')
    text = text.replace('from ..builder import HEADS', 'from mmseg.registry import MODELS as HEADS')
    text = text.replace('from .decode_head import BaseDecodeHead', 'from mmseg.models.decode_heads.decode_head import BaseDecodeHead')
    text = text.replace('from .Enblock import *', '')
    text = text.replace('MAA_segformer1', 'PaperUWMAAHead')
    (DST / 'uw_head.py').write_text(text, encoding='utf-8')
    print('Prepared UISS-Net and UWSegFormer API adapters')

if __name__ == '__main__':
    main()
