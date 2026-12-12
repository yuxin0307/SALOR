_base_ = '../_base_/salor.py'

benchmark = dict(name='coco_object', images=5000, reference_miou=32.73)

model = dict(
    name_path='configs/cls_coco_object.txt',
    json_path='configs/cls_coco_object.json',
    prob_thd=0.0,
)

test_dataloader = dict(
    dataset=dict(
        data_prefix=dict(
            img_path='images/val2017',
            seg_map_path='annotations/val2017_objectTrainIds_corrected',
        ),
        reduce_zero_label=False,
        type='COCOObjectCorrectedDataset',
        seg_map_suffix='_objectTrainIds.png',
        data_root='data/coco_stuff164k',
    ),
)
