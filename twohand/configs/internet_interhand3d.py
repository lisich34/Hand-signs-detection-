# Vendored from MMPose (Apache-2.0 License)
# Source: configs/hand_3d_keypoint/internet/interhand3d/
#         internet_res50_4xb16-20e_interhand3d-256x256.py
# Only the inference-relevant model definition is kept; training pipelines,
# optimizers and dataloaders are intentionally omitted.
_base_ = ['_base_/default_runtime.py']

# codec settings (must match the published checkpoint)
codec = dict(
    type='Hand3DHeatmap',
    image_size=[256, 256],
    root_heatmap_size=64,
    heatmap_size=[64, 64, 64],
    sigma=2.5,
    max_bound=255,
    depth_size=64)

# model settings
model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True),
    backbone=dict(
        type='ResNet',
        depth=50,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    head=dict(
        type='InternetHead',
        keypoint_head_cfg=dict(
            in_channels=2048,
            out_channels=21 * 64,
            depth_size=codec['depth_size'],
            deconv_out_channels=(256, 256, 256),
            deconv_kernel_sizes=(4, 4, 4),
        ),
        root_head_cfg=dict(
            in_channels=2048,
            heatmap_size=codec['root_heatmap_size'],
            hidden_dims=(512, ),
        ),
        hand_type_head_cfg=dict(
            in_channels=2048,
            num_labels=2,
            hidden_dims=(512, ),
        ),
        decoder=codec),
    test_cfg=dict(flip_test=False))

# --------------------------------------------------------------------------- #
# Inference pipeline — ``mmpose.apis.inference_topdown`` reads the pipeline
# from ``test_dataloader.dataset.pipeline`` (the dataset itself is never built).
# --------------------------------------------------------------------------- #
data_mode = 'topdown'
data_root = 'data/interhand2.6m/'

val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['image_size']),
    dict(
        type='PackPoseInputs',
        meta_keys=('id', 'img_id', 'img_path', 'rotation', 'img_shape',
                   'focal', 'principal_pt', 'input_size', 'input_center',
                   'input_scale', 'hand_type', 'hand_type_valid', 'flip',
                   'flip_indices', 'abs_depth'))
]

test_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='InterHand3DDataset',
        ann_file='annotations/all/InterHand2.6M_test_data.json',
        camera_param_file='annotations/all/InterHand2.6M_test_camera.json',
        joint_file='annotations/all/InterHand2.6M_test_joint_3d.json',
        use_gt_root_depth=True,
        rootnet_result_file=None,
        data_mode=data_mode,
        data_root=data_root,
        data_prefix=dict(img='images/test/'),
        pipeline=val_pipeline,
        test_mode=True,
    ))
