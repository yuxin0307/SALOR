_base_ = '../_base_/salor.py'

benchmark = dict(name='pc59', images=5105, reference_miou=36.78)

model = dict(
    name_path='configs/cls_pc59.txt',
    json_path='configs/cls_pc59.json',
)

test_dataloader = dict(
    dataset=dict(
        ann_file='ImageSets/Main/val.txt',
        data_prefix=dict(
            img_path='JPEGImages',
            seg_map_path='SegmentationClassContext_pc59_trainIds',
        ),
        reduce_zero_label=False,
        type='PascalContext59Dataset',
        data_root='data/VOC2010',
    ),
)
