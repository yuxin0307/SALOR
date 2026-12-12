_base_ = '../_base_/salor.py'

benchmark = dict(name='ade20k', images=2000, reference_miou=17.53)

model = dict(
    name_path='configs/cls_ade20k.txt',
    json_path='configs/cls_ade20k.json',
)

test_dataloader = dict(
    dataset=dict(
        data_prefix=dict(
            img_path='images/validation',
            seg_map_path='annotations/validation',
        ),
        type='ADE20KDataset',
        data_root='data/ADEChallengeData2016',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(2048, 336), type='Resize'),
            dict(reduce_zero_label=True, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
    ),
)
