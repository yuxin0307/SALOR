import math
import unittest

from PIL import Image
import torch

from salor_visual import (
    SpatialWalkBuilder, VisionTransformer, WalkOptions, apply_spatial_walk,
    graph_edges, rgb_boundaries,
)


def color_wall(grid=(4, 6), patch=4, wall=True):
    height, width = grid
    rgb = torch.zeros(3, height * patch, width * patch)
    if wall:
        rgb[:, :, (width // 2) * patch:] = 1
    return rgb


class SpatialGraphTests(unittest.TestCase):
    def test_clip_global_interface_accepts_images_without_rgb_graph(self):
        from clip.model import CLIP

        torch.manual_seed(42)
        model = CLIP(embed_dim=4, image_resolution=32, vision_layers=2,
                     vision_width=64, vision_patch_size=16,
                     context_length=4, vocab_size=20, transformer_width=8,
                     transformer_heads=2, transformer_layers=2).eval()
        with torch.no_grad():
            image_logits, text_logits = model(torch.randn(1, 3, 32, 32), torch.tensor([[1, 2, 3, 4]]))
        self.assertEqual(image_logits.shape, (1, 1))
        torch.testing.assert_close(image_logits.T, text_logits)
        self.assertEqual(model.visual.walk_summary()['images'], 0)

    def test_walk_affinity_has_zero_diagonal_and_preserves_identity_at_zero_alpha(self):
        logits = torch.tensor([[[1., 2.], [3., 4.]]])
        affinity = torch.tensor([[[10., 2.], [3., 10.]]])
        spatial = torch.full((2, 2), 0.5)
        propagated, _ = apply_spatial_walk(logits, affinity, spatial, 1.0)
        torch.testing.assert_close(propagated, logits.flip(1), atol=0, rtol=0)
        identity, _ = apply_spatial_walk(logits, affinity, spatial, 0.0)
        torch.testing.assert_close(identity, logits, atol=0, rtol=0)

    def test_rgb_wall_reduces_cross_boundary_walk_mass(self):
        grid = (4, 6)
        rgb = color_wall(grid)
        left = torch.arange(math.prod(grid)).remainder(grid[1]) < grid[1] // 2
        unweighted, _ = SpatialWalkBuilder(WalkOptions(boundary_strength=0.0)).build(rgb, grid, 4)
        weighted, _ = SpatialWalkBuilder(WalkOptions()).build(rgb, grid, 4)
        self.assertLess(float(weighted[left][:, ~left].sum()), 0.1 * float(unweighted[left][:, ~left].sum()))
        torch.testing.assert_close(weighted.sum(1), torch.ones(math.prod(grid)), atol=1e-6, rtol=1e-6)

    def test_gradient_sees_border_with_equal_patch_means(self):
        rgb = torch.zeros(3, 8, 16)
        rgb[:, :, 4:8] = 1
        rgb[:, :, 12:16] = 1
        horizontal, _, _ = rgb_boundaries(rgb, (1, 2), 8, WalkOptions())
        self.assertEqual(float(horizontal[0, 0]), 1.0)

    def test_walk_is_stochastic_and_support_is_hop_limited(self):
        grid = (4, 6)
        spatial, stats = SpatialWalkBuilder(WalkOptions()).build(color_wall(grid), grid, 4)
        coords = torch.stack(torch.meshgrid(torch.arange(grid[0]), torch.arange(grid[1]), indexing='ij'), -1)
        coords = coords.reshape(-1, 2)
        distances = (coords[:, None] - coords[None, :]).abs().amax(-1)
        self.assertFalse((spatial[distances > 3] > 0).any())
        torch.testing.assert_close(spatial.sum(1), torch.ones(math.prod(grid)), atol=2e-6, rtol=1e-6)
        self.assertLess(stats['spatial_row_error'], 2e-6)

    def test_no_wraparound_edges_and_degenerate_grids(self):
        for grid in ((1, 1), (1, 4), (4, 1), (3, 7)):
            spatial, _ = SpatialWalkBuilder(WalkOptions()).build(color_wall(grid), grid, 4)
            self.assertTrue(torch.isfinite(spatial).all())
            torch.testing.assert_close(spatial.sum(1), torch.ones(math.prod(grid)), atol=1e-6, rtol=1e-6)
        start, end = graph_edges((3, 7), torch.device('cpu'))
        self.assertFalse(((start == 6) & (end == 7)).any())

    def test_visual_rebuilds_walk_and_keeps_gaussian_prior(self):
        torch.manual_seed(42)
        visual = VisionTransformer(32, 16, 8, 2, 2, 4).eval()
        omega = visual._get_attention_addition((2, 3)).clone()
        features = []
        for wall in (False, True):
            rgb = color_wall((2, 3), 16, wall)
            pil_rgb = Image.fromarray((rgb.permute(1, 2, 0).numpy() * 255).astype('uint8'))
            with torch.no_grad():
                dense, _ = visual(torch.zeros_like(rgb)[None], pil_rgb)
            features.append(dense)
        self.assertEqual(visual.walk_summary()['images'], 2)
        self.assertFalse(torch.equal(*features))
        torch.testing.assert_close(visual._get_attention_addition((2, 3)), omega, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
