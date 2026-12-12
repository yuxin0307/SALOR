_base_ = '../_base_/salor.py'

benchmark = dict(name='coco_stuff', images=5000, reference_miou=23.86)

model = dict(
    name_path='configs/cls_coco_stuff.txt',
    json_path='configs/cls_coco_stuff.json',
)

test_dataloader = dict(
    dataset=dict(
        data_prefix=dict(
            img_path='images/val2017',
            seg_map_path='annotations/val2017',
        ),
        seg_map_suffix='_labelTrainIds.png',
        type='COCOStuffDataset',
        data_root='data/coco_stuff164k',
    ),
)
