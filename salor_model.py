"""MMSegmentation entry point for SALOR inference."""

import json
from pathlib import Path

from mmengine.hooks import Hook
from mmengine.structures import PixelData
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmseg.models.segmentors import BaseSegmentor
from mmseg.registry import HOOKS, MODELS
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

import clip
from salor_text import UpwardProjection
from salor_visual import WalkOptions


@MODELS.register_module()
class SALORSegmentor(BaseSegmentor):
    def __init__(
        self, clip_path, name_path, json_path, class_names=None, device='cuda',
        gaussian_std=5.0, propagation_alpha=0.85, walk=None, projection=None,
        prob_thd=0.1, logit_scale=40, slide_crop=0, slide_stride=112,
    ):
        super().__init__(data_preprocessor=SegDataPreProcessor(
            mean=[122.771, 116.746, 104.094],
            std=[68.501, 66.632, 70.323],
            rgb_to_bgr=True,
        ))
        self.net, _ = clip.load(clip_path, device=device, jit=False)
        self.net.visual.configure_walk(gaussian_std, propagation_alpha, WalkOptions(**(walk or {})))
        self.text = UpwardProjection(
            self.net, name_path, json_path, device, class_names, **(projection or {})
        )
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.slide_crop = slide_crop
        self.slide_stride = slide_stride
        self.inv_normalize = transforms.Normalize(
            mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.255],
            std=[1 / 0.229, 1 / 0.224, 1 / 0.255],
        )

    def extract_feat(self, inputs):
        if inputs.ndim != 4 or inputs.shape[0] != 1:
            raise ValueError('SALOR expects one image per batch')
        pixels = self.inv_normalize(inputs[0].cpu()).permute(1, 2, 0).numpy() * 255
        rgb_image = Image.fromarray(pixels.astype('uint8'))
        features, _ = self.net.encode_image(inputs, rgb_image, return_all=True)
        return features / features.norm(dim=-1, keepdim=True)

    def encode_decode(self, inputs, batch_img_metas=None):
        logits = self.text(self.extract_feat(inputs))
        height, width = inputs.shape[-2:]
        patch_size = self.net.visual.patch_size
        grid = (height // patch_size, width // patch_size)
        logits = logits.permute(0, 2, 1).reshape(1, logits.shape[-1], *grid)
        return F.interpolate(logits, size=(height, width), mode='bilinear', align_corners=False)

    def slide_inference(self, inputs):
        stride = self.slide_stride
        crop = self.slide_crop
        stride_h, stride_w = (stride, stride) if isinstance(stride, int) else stride
        crop_h, crop_w = (crop, crop) if isinstance(crop, int) else crop
        height, width = inputs.shape[-2:]
        rows = max(height - crop_h + stride_h - 1, 0) // stride_h + 1
        cols = max(width - crop_w + stride_w - 1, 0) // stride_w + 1
        scores = inputs.new_zeros((1, len(self.text.query_idx), height, width))
        coverage = inputs.new_zeros((1, 1, height, width))
        for row in range(rows):
            bottom = min(row * stride_h + crop_h, height)
            top = max(bottom - crop_h, 0)
            for col in range(cols):
                right = min(col * stride_w + crop_w, width)
                left = max(right - crop_w, 0)
                logits = self.encode_decode(inputs[:, :, top:bottom, left:right])
                scores += F.pad(logits, (left, width - right, top, height - bottom))
                coverage[:, :, top:bottom, left:right] += 1
        if (coverage == 0).any():
            raise ValueError('Sliding window stride leaves pixels without predictions')
        return scores / coverage

    def predict(self, inputs, data_samples=None):
        logits = self.slide_inference(inputs) if self.slide_crop else self.encode_decode(inputs)
        size = data_samples[0].metainfo['ori_shape'] if data_samples else inputs.shape[-2:]
        logits = F.interpolate(logits, size=size, mode='bilinear', align_corners=False)
        probabilities = (logits[0] * self.logit_scale).softmax(0)
        if probabilities.shape[0] != self.text.num_classes:
            membership = F.one_hot(self.text.query_idx, num_classes=self.text.num_classes)
            membership = membership.T.reshape(self.text.num_classes, -1, 1, 1)
            probabilities = (probabilities.unsqueeze(0) * membership).max(1)[0]
        prediction = probabilities.argmax(0, keepdim=True)
        if self.prob_thd > 0 and self.text.background_index is not None:
            low_confidence = probabilities.max(0, keepdim=True)[0] < self.prob_thd
            prediction[low_confidence] = self.text.background_index
        if not data_samples:
            return prediction
        data_samples[0].set_data(dict(
            seg_logits=PixelData(data=probabilities),
            pred_sem_seg=PixelData(data=prediction),
        ))
        return data_samples

    def _forward(self, inputs, data_samples=None):
        return self.encode_decode(inputs)

    def loss(self, inputs, data_samples):
        raise NotImplementedError('SALOR performs inference without training')


@HOOKS.register_module()
class SALORDiagnostics(Hook):
    def after_test_epoch(self, runner, metrics=None):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        visual = model.net.visual
        report = visual.walk_summary()
        report.update(metrics=metrics, gaussian_prior_std=visual.gaussian_std,
                      propagation_alpha=visual.alpha, text_mode='upward_projection')
        path = Path(runner.work_dir) / 'salor_diagnostics.json'
        path.write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
        runner.logger.info('SALOR diagnostics saved to %s', path)
