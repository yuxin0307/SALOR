"""SALOR visual encoder: Procrustes, Gaussian prior and RGB graph diffusion."""
from collections import OrderedDict
from dataclasses import dataclass, asdict
import math
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.width = width
        self.heads = heads
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        self.gaussian_std = 5.0
        self.addition_cache = {}
        self.alpha = 0.85
        self.walk = SpatialWalkBuilder(WalkOptions())
        self.walk_images = 0
        self.walk_totals = {}

    def configure_walk(self, gaussian_std, alpha, options):
        if gaussian_std <= 0:
            raise ValueError('gaussian_std must be positive')
        self.gaussian_std = gaussian_std
        self.alpha = alpha
        self.addition_cache.clear()
        self.walk = SpatialWalkBuilder(options)
        self.walk_images = 0
        self.walk_totals.clear()

    def forward(self, x, rgb_image, return_all=True, return_cls=False):
        _, _, height, width = x.shape
        n_patches = (height // self.patch_size, width // self.patch_size)
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) +
                       torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        if x.shape[1] != self.positional_embedding.shape[0]:
            x = x + self.interpolate_pos_encoding(x, height, width).to(x.dtype)
        else:
            x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)
        for block in self.transformer.resblocks[:-1]:
            x = block(x)
        block = self.transformer.resblocks[-1]
        last_tokens = block(x).permute(1, 0, 2)
        last = self.ln_post(last_tokens[:, 0, :]) @ self.proj
        if return_cls:
            return last
        if rgb_image is None or rgb_image.size != (width, height):
            raise ValueError('Dense inference requires an RGB image aligned with the input tensor')
        rgb = np.array(rgb_image.convert('RGB'), dtype=np.float32, copy=True) / 255.
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).to(x.device)
        spatial, stats = self.walk.build(rgb, n_patches, self.patch_size)
        x, kernel_stats = self.custom_attn(block.attn, block.ln_1(x), n_patches, spatial)
        self.walk_images += 1
        for name, value in (stats | kernel_stats).items():
            self.walk_totals[name] = self.walk_totals.get(name, 0.0) + float(value)
        x = x.permute(1, 0, 2)
        features = self.ln_post(x) @ self.proj
        if return_all:
            return features, last
        x = self.ln_post(x[:, 0, :])
        return x @ self.proj if self.proj is not None else x

    def custom_attn(self, attn_layer, x, n_patches, spatial):
        heads = attn_layer.num_heads
        _, batch, embed_dim = x.size()
        head_dim = embed_dim // heads
        scale = head_dim ** -0.5
        q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(-1, batch * heads, head_dim).transpose(0, 1)[:, 1:, :]
        k = k.contiguous().view(-1, batch * heads, head_dim).transpose(0, 1)[:, 1:, :]
        v = v.contiguous().view(-1, batch * heads, head_dim).transpose(0, 1)[:, 1:, :]
        qf = q.float()
        k_pa = self._procrustes_align_keys(q, k).float()
        pa_qk = torch.bmm(qf, k_pa.transpose(1, 2)) * float(scale)
        pa_kk = torch.bmm(k_pa, k_pa.transpose(1, 2)) * float(scale)
        relation_logits = 0.5 * (pa_qk + pa_kk)
        relation_logits = relation_logits + self._get_attention_addition(n_patches).float()
        relation_logits, stats = apply_spatial_walk(relation_logits, pa_kk, spatial, self.alpha)
        weights = F.softmax(relation_logits, dim=-1).to(dtype=v.dtype)
        output = torch.bmm(weights, v)
        output = output.transpose(0, 1).contiguous().view(-1, batch, embed_dim)
        return attn_layer.out_proj(output), stats

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.positional_embedding.shape[0] - 1
        if npatch == N and w == h:
            return self.positional_embedding
        class_pos_embed = self.positional_embedding[[0]]
        patch_pos_embed = self.positional_embedding[1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2), mode='bicubic',
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)), align_corners=False, recompute_scale_factor=False
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)


    @staticmethod
    def gaussian_window(dim1, dim2, std=1.):
        constant = 1 / (std * math.sqrt(2))
        ks = list()
        for dim in [dim1, dim2]:
            start = -(dim - 1) / 2.0
            k = torch.linspace(start=start * constant,
                               end=(start + (dim - 1)) * constant,
                               steps=dim,
                               dtype=torch.float)
            ks.append(k)
        dist_square_to_mu = (torch.stack(torch.meshgrid(*ks, indexing='ij')) ** 2).sum(0)
        return torch.exp(-dist_square_to_mu)


    @staticmethod
    def get_attention_addition(dim1, dim2, window, adjust_for_cls=False):
        m = torch.einsum('ij,kl->ijkl', torch.eye(dim1), torch.eye(dim2))
        m = m.permute((0, 3, 1, 2)).contiguous()  # m[ijkl] = 1 iff (i, j) == (k, l)
        out = F.conv2d(m.view(-1, dim1, dim2).unsqueeze(1), window.unsqueeze(0).unsqueeze(1), padding='same').squeeze(1)
        out = out.view(dim1 * dim2, dim1 * dim2)
        if adjust_for_cls:
            v_adjusted = torch.vstack([torch.zeros((1, dim1 * dim2)), out])
            out = torch.hstack([torch.zeros((dim1 * dim2 + 1, 1)), v_adjusted])
        return out


    @staticmethod
    def _procrustes_align_keys(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Align CLIP keys to queries with a per-head orthogonal map.

        The centering is used only to estimate the map.  The returned keys keep
        the original token mean, matching the PA formulation used for attention.
        Shapes are [heads, tokens, head_dim].
        """
        qf, kf = q.float(), k.float()
        qc = qf - qf.mean(dim=1, keepdim=True)
        kc = kf - kf.mean(dim=1, keepdim=True)
        cross_cov = torch.bmm(kc.transpose(1, 2), qc)
        u, _, vh = torch.linalg.svd(cross_cov, full_matrices=False)
        rotation = torch.bmm(u, vh)
        return torch.bmm(kf, rotation).to(dtype=k.dtype)


    def walk_summary(self):
        return dict(
            settings=dict(neighbors=8, **asdict(self.walk.options)),
            images=self.walk_images,
            mean_diagnostics={
                name: value / max(self.walk_images, 1)
                for name, value in self.walk_totals.items()
            },
        )

    def _get_attention_addition(self, n_patches: Tuple[int, int]) -> torch.Tensor:

        addition = self.addition_cache.get(n_patches)
        
        if addition is None:
            window_size = [side * 2 - 1 for side in n_patches]
            window = self.gaussian_window(*window_size, std=self.gaussian_std)
            addition = self.get_attention_addition(
                *n_patches, window
            ).unsqueeze(0).to(self.class_embedding.dtype).to(self.class_embedding.device)
            self.addition_cache[n_patches] = addition
            
        return addition


@dataclass(frozen=True)
class WalkOptions:
    beta: tuple = (0.5, 0.3, 0.2)
    boundary_strength: float = 4.0
    boundary_quantile: float = 0.90
    boundary_band: int = 2
    patch_color_weight: float = 0.50

    def __post_init__(self):
        if len(self.beta) != 3 or min(self.beta) < 0 or abs(sum(self.beta) - 1) > 1e-6:
            raise ValueError(f'Invalid weights for the three-step walk: {self.beta}')


def rgb_boundaries(rgb, grid, patch_size, options):
    """Boundary = patch-color discontinuity + shared-border RGB gradient.

Gradients are maximized in a +/-2-pixel band around each shared border, then
averaged along that border. All operations use the input-scale RGB image.
"""
    h, w = map(int, grid)
    p = int(patch_size)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.shape[1] < h * p or rgb.shape[2] < w * p:
        raise ValueError(f'RGB/grid mismatch: {rgb.shape}, grid={grid}, patch={p}')
    image = rgb[:, :h*p, :w*p].float()
    means = F.avg_pool2d(image[None], kernel_size=p, stride=p)[0]
    color_h = ((means[:, :, 1:] - means[:, :, :-1]).square().mean(0)).sqrt()
    color_v = ((means[:, 1:, :] - means[:, :-1, :]).square().mean(0)).sqrt()
    band = options.boundary_band
    if w > 1:
        gx = (image[:, :, 1:] - image[:, :, :-1]).square().mean(0).sqrt()
        gx = F.max_pool2d(gx[None, None], (1, 2*band+1), stride=1, padding=(0, band))[0, 0]
        seams = torch.arange(1, w, device=rgb.device) * p - 1
        border_h = gx[:, seams].reshape(h, p, w-1).mean(1)
    else:
        border_h = color_h
    if h > 1:
        gy = (image[:, 1:, :] - image[:, :-1, :]).square().mean(0).sqrt()
        gy = F.max_pool2d(gy[None, None], (2*band+1, 1), stride=1, padding=(band, 0))[0, 0]
        seams = torch.arange(1, h, device=rgb.device) * p - 1
        border_v = gy[seams, :].reshape(h-1, w, p).mean(2)
    else:
        border_v = color_v
    blend = options.patch_color_weight
    raw_h = blend * color_h + (1-blend) * border_h
    raw_v = blend * color_v + (1-blend) * border_v
    raw = torch.cat((raw_h.flatten(), raw_v.flatten()))
    scale = torch.quantile(raw, options.boundary_quantile).clamp_min(1e-3) if raw.numel() else rgb.new_tensor(1.)
    return (raw_h / scale).clamp(0, 1), (raw_v / scale).clamp(0, 1), float(scale)


def graph_edges(grid, device):
    """Generate each edge of the eight-neighbor grid exactly once."""
    h, w = map(int, grid)
    ids = torch.arange(h * w, device=device).reshape(h, w)
    src = (ids[:, :-1], ids[:-1, :], ids[:-1, :-1], ids[:-1, 1:])
    dst = (ids[:, 1:], ids[1:, :], ids[1:, 1:], ids[1:, :-1])
    return torch.cat([edge.flatten() for edge in src]), torch.cat([edge.flatten() for edge in dst])


def edge_barriers(horizontal, vertical):
    # A diagonal follows the route with the lower maximum cardinal barrier.
    down_right = torch.minimum(torch.maximum(horizontal[:-1], vertical[:, 1:]),
                               torch.maximum(vertical[:, :-1], horizontal[1:]))
    down_left = torch.minimum(torch.maximum(horizontal[:-1], vertical[:, :-1]),
                              torch.maximum(vertical[:, 1:], horizontal[1:]))
    return torch.cat((horizontal.flatten(), vertical.flatten(),
                      down_right.flatten(), down_left.flatten()))


def walk_mixture(sparse_a, beta):
    power = sparse_a.to_dense()
    mixture = beta[0] * power
    for coefficient in beta[1:]:
        power = torch.sparse.mm(sparse_a, power)
        mixture = mixture + coefficient * power
    return mixture


class SpatialWalkBuilder:
    def __init__(self, options):
        self.options = options
        self.geometry_cache = OrderedDict()

    def build(self, rgb, grid, patch_size):
        options = self.options
        n = math.prod(grid)
        bh, bv, boundary_scale = rgb_boundaries(rgb, grid, patch_size, options)
        key = (*map(int, grid), str(rgb.device))
        if key not in self.geometry_cache:
            self.geometry_cache[key] = graph_edges(grid, rgb.device)
            if len(self.geometry_cache) > 16:
                self.geometry_cache.popitem(last=False)
        self.geometry_cache.move_to_end(key)
        a, b = self.geometry_cache[key]
        boundary = edge_barriers(bh, bv)
        weights = (-options.boundary_strength * boundary).exp()
        src = torch.cat((a, b))
        dst = torch.cat((b, a))
        values = torch.cat((weights, weights))
        row_sum = rgb.new_zeros(n).float().scatter_add_(0, src, values)
        if n == 1:
            src = dst = torch.zeros(1, device=rgb.device, dtype=torch.long)
            values = rgb.new_ones(1).float()
            row_sum.fill_(1)
        values = values / row_sum[src].clamp_min(1e-12)
        sparse_a = torch.sparse_coo_tensor(torch.stack((src, dst)), values, (n, n)).coalesce()
        spatial = walk_mixture(sparse_a, options.beta)
        mass_on_boundary = (spatial[a, b] + spatial[b, a])[boundary >= 1-1e-6].sum() / n
        stats = dict(tokens=n, mean_graph_degree=float(sparse_a._nnz() / n),
                     rgb_boundary_scale=boundary_scale,
                     strong_rgb_edge_fraction=float(boundary.ge(1-1e-6).float().mean()) if boundary.numel() else 0.,
                     direct_strong_boundary_probability=float(mass_on_boundary),
                     spatial_offdiagonal_density=float(((spatial > 0).sum()-spatial.diag().gt(0).sum()) / max(n*(n-1), 1)),
                     spatial_diagonal_mass=float(spatial.diag().mean()),
                     spatial_row_error=float((spatial.sum(1)-1).abs().max()))
        return spatial, stats



def apply_spatial_walk(relation_logits, range_logits, spatial, alpha):
    """Weight aligned key affinity by the spatial walk and diffuse the relation."""
    key_prob = F.softmax(range_logits, dim=-1)
    kernel = spatial.unsqueeze(0) * key_prob
    kernel = kernel.clone()
    kernel.diagonal(dim1=-2, dim2=-1).fill_(0.)
    mass = kernel.sum(dim=-1, keepdim=True)
    kernel = kernel / mass.clamp_min(1e-6)
    diffused = torch.bmm(kernel, relation_logits.float())
    alpha = float(max(0., min(1., alpha)))
    output = ((1-alpha)*relation_logits.float() + alpha*diffused).to(dtype=relation_logits.dtype)
    stats = dict(kernel_floor_fraction=float((mass < 1e-6).float().mean()),
                 kernel_zero_fraction=float((mass == 0).float().mean()),
                 kernel_row_error=float((kernel.sum(-1)-1).abs().mean()))
    return output, stats
