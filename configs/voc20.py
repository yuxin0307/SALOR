_base_ = '../_base_/salor.py'

benchmark = dict(name='voc20', images=1449, reference_miou=82.03)

model = dict(
    name_path='configs/cls_voc20.txt',
    json_path='configs/cls_voc21.json',
    class_names=('aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car',
                'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
                'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train',
                'tvmonitor'),
)

test_dataloader = dict(
    dataset=dict(
        ann_file='ImageSets/Segmentation/val.txt',
        data_prefix=dict(
            img_path='JPEGImages',
            seg_map_path='SegmentationClass',
        ),
        type='PascalVOC20Dataset',
        reduce_zero_label=True,
        data_root='data/VOC2012',
    ),
)
