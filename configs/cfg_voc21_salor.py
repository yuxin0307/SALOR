custom_hooks = [
    dict(type='SALORDiagnostics'),
]
custom_imports = dict(
    allow_failed_imports=False, imports=[
        'salor_model',
    ])
data_root = './data/VOC2012'
dataset_type = 'PascalVOCDataset'
default_hooks = dict(
    checkpoint=dict(by_epoch=False, interval=2000, type='CheckpointHook'),
    logger=dict(interval=100, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'))
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    seed=42)
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)
model = dict(
    type='SALORSegmentor',
    clip_path='./weights/ViT-B-16.pt',
    name_path='./configs/cls_voc21.txt',
    json_path='./configs/cls_voc21.json',
    class_names=(
        'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
        'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train',
        'tvmonitor',
    ),
    gaussian_std=5.0,
    propagation_alpha=0.85,
    walk=dict(
        beta=(0.5, 0.3, 0.2),
        boundary_band=2,
        boundary_quantile=0.9,
        boundary_strength=4.0,
        patch_color_weight=0.5,
    ),
    projection=dict(
        part_alpha=0.7,
        part_beta=0.5,
        part_temperature=0.1,
        specificity_margin=0.05,
        specificity_temperature=0.05,
        upward_weight=0.2,
        anchor_weight=1.0,
        projection_lr=0.1,
        projection_steps=3,
        class_temperature=0.025,
    ),
    prob_thd=0.1,
)
randomness = dict(seed=42)
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='ImageSets/Segmentation/val.txt',
        data_prefix=dict(
            img_path='JPEGImages', seg_map_path='SegmentationClass'),
        data_root='./data/VOC2012',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                2048,
                336,
            ), type='Resize'),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        type='PascalVOCDataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
    ], type='IoUMetric')
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=(
        2048,
        336,
    ), type='Resize'),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = './work_logs/voc21_full'
