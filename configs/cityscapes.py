_base_ = '../_base_/salor.py'

benchmark = dict(name='cityscapes', images=500, reference_miou=23.42)

model = dict(
    name_path='configs/cls_cityscapes.txt',
    json_path='configs/cls_cityscapes.json',
    class_names=('road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
                'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky',
                'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle',
                'bicycle'),
)

test_dataloader = dict(
    dataset=dict(
        data_prefix=dict(
            img_path='leftImg8bit/val',
            seg_map_path='gtFine/val',
        ),
        type='CityscapesDataset',
        data_root='data/cityscapes',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(2048, 560), type='Resize'),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
    ),
)
