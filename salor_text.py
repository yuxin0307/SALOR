"""Class prompt embeddings and part-to-class upward projection."""

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

import clip
from prompts.imagenet_template import openai_imagenet_template


def read_class_prompts(path):
    """Return one ordered tuple of prompt synonyms per class."""
    prompts = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        synonyms = tuple(word.strip() for word in line.split(',') if word.strip())
        if not synonyms:
            raise ValueError(f'Empty class definition in {path}: {line!r}')
        prompts.append(synonyms)
    if not prompts:
        raise ValueError(f'No classes found in {path}')
    return prompts


def normalize_name(name):
    return re.sub(r'[^a-z0-9]+', '', name.strip().lower().replace('&', 'and'))


def read_class_parts(path, class_names, prompts):
    """Match each class to the JSON using its canonical name and synonyms."""
    hierarchy = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(hierarchy, dict):
        raise ValueError(f'Expected a JSON object in {path}')
    normalized = {}
    for name, parts in hierarchy.items():
        if not isinstance(parts, list) or not all(isinstance(part, str) for part in parts):
            raise ValueError(f'Parts for {name!r} must be a list of strings in {path}')
        key = normalize_name(name)
        if key in normalized:
            raise ValueError(f'Ambiguous class name {name!r} in {path}')
        normalized[key] = parts

    class_parts = []
    for name, synonyms in zip(class_names, prompts):
        candidates = (name, *synonyms)
        parts = next((hierarchy[c] for c in candidates if c in hierarchy), None)
        if parts is None:
            keys = (normalize_name(c) for c in candidates)
            parts = next((normalized[key] for key in keys if key in normalized), None)
        if parts is None:
            if normalize_name(name) not in ('background', 'bg'):
                raise ValueError(f'Missing part knowledge for {name!r} in {path}')
            parts = []
        class_parts.append(tuple(part.strip() for part in parts if part.strip()))
    return class_parts


class UpwardProjection:
    """Project patch scores toward consistency with class-specific part evidence."""

    def __init__(
        self, net, name_path, json_path, device, class_names=None,
        part_temperature=0.10, part_alpha=0.70, part_beta=0.50,
        specificity_margin=0.05, specificity_temperature=0.05,
        upward_weight=0.20, anchor_weight=1.0, projection_lr=0.10,
        projection_steps=3, class_temperature=0.025,
    ):
        prompts = read_class_prompts(name_path)
        self.class_names = tuple(class_names) if class_names is not None else tuple(
            synonyms[0] for synonyms in prompts
        )
        self.num_classes = len(self.class_names)
        if self.num_classes != len(prompts):
            raise ValueError('Class names and prompt lines must have the same length')
        self.background_index = next(
            (i for i, name in enumerate(self.class_names)
             if normalize_name(name) in ('background', 'bg')),
            None,
        )
        class_parts = read_class_parts(json_path, self.class_names, prompts)

        words = [word for synonyms in prompts for word in synonyms]
        self.query_idx = torch.tensor(
            [index for index, synonyms in enumerate(prompts) for _ in synonyms],
            dtype=torch.long, device=device,
        )
        self.class_query_indices = tuple(
            torch.where(self.query_idx == index)[0] for index in range(self.num_classes)
        )
        self.part_temperature = max(float(part_temperature), 1e-4)
        self.part_alpha = min(max(float(part_alpha), 0.0), 1.0)
        self.part_beta = max(float(part_beta), 0.0)
        self.upward_weight = max(float(upward_weight), 0.0)
        self.anchor_weight = max(float(anchor_weight), 0.0)
        self.projection_lr = max(float(projection_lr), 0.0)
        self.projection_steps = max(int(projection_steps), 0)
        self.class_temperature = max(float(class_temperature), 1e-4)
        specificity_temperature = max(float(specificity_temperature), 1e-4)

        embeddings = {}
        with torch.no_grad():
            for word in dict.fromkeys(words + [part for parts in class_parts for part in parts]):
                queries = clip.tokenize([template(word) for template in openai_imagenet_template])
                feature = net.encode_text(queries.to(device))
                feature = feature / feature.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                feature = feature.mean(dim=0)
                embeddings[word] = (feature / feature.norm().clamp_min(1e-6)).detach()
        self.query_features = torch.stack([embeddings[word] for word in words])
        dtype = self.query_features.dtype
        class_features = torch.stack([
            F.normalize(self.query_features.index_select(0, indices).float().mean(0), dim=0).to(dtype)
            for indices in self.class_query_indices
        ])

        self.part_evidence = []
        for index, parts in enumerate(class_parts):
            if not parts:
                continue
            features = torch.stack([embeddings[part] for part in parts]).to(dtype)
            parent = class_features[index].float()
            if self.num_classes > 1:
                others = torch.arange(self.num_classes, device=device) != index
                positive = torch.matmul(features.float(), parent)
                negative = torch.matmul(features.float(), class_features[others].float().t())
                specificity = torch.sigmoid(
                    (positive - negative.max(dim=-1).values - specificity_margin)
                    / specificity_temperature
                )
            else:
                specificity = features.new_ones(len(parts), dtype=torch.float32)
            direction = parent.to(dtype)
            residual = features - torch.matmul(features, direction.unsqueeze(-1)) * direction.unsqueeze(0)
            residual = F.normalize(residual.float(), dim=-1).to(dtype)
            self.part_evidence.append((index, features, residual, specificity.to(dtype)))

    def part_predicates(self, image_features):
        patches = image_features.squeeze(0).float()
        predicates = []
        for index, features, residual, specificity in self.part_evidence:
            raw_scores = torch.matmul(patches, features.float().t())
            residual_scores = torch.matmul(patches, residual.float().t())
            scores = self.part_alpha * raw_scores + (1.0 - self.part_alpha) * residual_scores
            mean = scores.mean(dim=0, keepdim=True)
            std = scores.std(dim=0, keepdim=True, unbiased=False)
            threshold = mean + self.part_beta * std
            truth = torch.sigmoid((scores - threshold) / self.part_temperature)
            predicates.append((index, truth.detach(), specificity.float().detach()))
        return predicates

    def __call__(self, image_features):
        """Return patch scores for the original prompt queries."""
        if image_features.ndim != 3 or image_features.shape[0] != 1:
            raise ValueError('Upward projection expects patch features from one image')
        query_scores = torch.matmul(image_features, self.query_features.t())
        predicates = self.part_predicates(image_features)
        if not predicates or self.projection_steps <= 0 or self.upward_weight <= 0:
            return query_scores

        class_scores = torch.stack([
            query_scores.index_select(-1, indices).max(dim=-1).values
            for indices in self.class_query_indices
        ], dim=-1)
        target = class_scores.squeeze(0).float().detach()
        scores = target.clone().requires_grad_(True)
        for _ in range(self.projection_steps):
            with torch.enable_grad():
                probabilities = F.softmax(scores / self.class_temperature, dim=-1)
                terms = []
                for index, truth, specificity in predicates:
                    violation = F.relu(truth - probabilities[:, index].unsqueeze(-1))
                    terms.append(
                        (violation * specificity.view(1, -1)).sum(dim=-1)
                        / (specificity.sum() + 1e-6)
                    )
                upward_loss = torch.stack(terms, dim=0).mean()
                anchor_loss = (scores - target).square().mean()
                energy = self.anchor_weight * anchor_loss + self.upward_weight * upward_loss
                gradient = torch.autograd.grad(energy, scores, create_graph=False)[0]
            scores = (scores - self.projection_lr * gradient).detach().requires_grad_(True)

        delta = (scores.detach() - target).unsqueeze(0)
        indices = self.query_idx.view(1, 1, -1).expand(1, query_scores.shape[1], -1)
        return query_scores + delta.gather(-1, indices).to(query_scores.dtype)
