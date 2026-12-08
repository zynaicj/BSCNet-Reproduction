import numpy as np
from PIL import Image

from mmcv.transforms import BaseTransform
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadBoundaryMask(BaseTransform):

    def transform(self, results):


        seg_map_path = results['seg_map_path']


        boundary_path = seg_map_path.replace(
            'Segmentation',
            'boundary'
        )


        boundary = np.array(Image.open(boundary_path))


        boundary = boundary.astype(np.float32) / 255.0


        results['gt_boundary_map'] = boundary
        results.setdefault('seg_fields', []).append('gt_boundary_map')

        return results
