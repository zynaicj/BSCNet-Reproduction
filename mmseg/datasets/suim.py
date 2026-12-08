from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class SUIMDataset(BaseSegDataset):

    METAINFO = dict(

        classes=(

            'background',

            'human_diver',

            'aquatic_plants',

            'wrecks_ruins',

            'robots',

            'reefs',

            'fish',

            'sea_floor'
        ),

        palette=[

            [0, 0, 0],

            [255, 0, 0],

            [0, 255, 0],

            [255, 255, 0],

            [0, 0, 255],

            [255, 0, 255],

            [0, 255, 255],

            [128, 128, 128]
        ]
    )

    def __init__(self,
                 img_suffix='.jpg',
                 seg_map_suffix='.png',
                 **kwargs):

        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            **kwargs)
