"""Check real branch gradients, shape compatibility and checkpoint safety."""
import io
import unittest

import torch

from model.MBC import MultiStreamWaveletNet
from model.context_net import MultiStreamWaveletNetContext, DeepResidualContext
from quality_pairing import pair_objective


class ContextModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_parameter_budget_and_zero_scale_preserves_original_forward(self):
        torch.manual_seed(1)
        original = MultiStreamWaveletNet(embed_dim=128).eval()
        torch.manual_seed(1)
        model = MultiStreamWaveletNetContext(embed_dim=128).eval()
        self.assertEqual(sum(p.numel() for p in original.parameters()), 341670)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 377383)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        with torch.no_grad():
            model.stream_fuse.context.scale.zero_()
            # Even image dimensions can produce odd feature dimensions.
            x = torch.randn(2, 3, 34, 38)
            torch.testing.assert_close(model(x), original(x), rtol=0, atol=0)
            torch.testing.assert_close(model(x, True), original(x, True), rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(original.state_dict(), strict=True)

    def test_all_streams_and_context_receive_gradients_and_update(self):
        torch.manual_seed(8)
        model = MultiStreamWaveletNetContext(embed_dim=128)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        logits = model(torch.randn(4, 3, 64, 64)).reshape(2, 2, 2)
        loss, _, _ = pair_objective(logits, torch.tensor([0, 1]), .1)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for prefix in ('stem', 'dwt', 'msdc', 'spatial_ctx', 'stream_fuse.context.down',
                       'stream_fuse.context.context', 'fusion', 'classifier'):
            self.assertGreater(sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                                   if n.startswith(prefix)), 0, prefix)
        self.assertGreater(model.stream_fuse.context.scale.grad.abs().item(), 0)
        optimizer.step()
        for prefix in ('stem', 'stream_fuse.context.down', 'stream_fuse.context.context', 'classifier'):
            self.assertTrue(any(not torch.equal(before[n], p) for n, p in model.named_parameters()
                                if n.startswith(prefix)), prefix)

    def test_shape_and_checkpoint_round_trip(self):
        branch = DeepResidualContext(16).eval()
        with torch.no_grad():
            x = torch.randn(1, 16, 17, 19)
            self.assertEqual(branch(x).shape, x.shape)
            model = MultiStreamWaveletNetContext().eval()
            image = torch.randn(1, 3, 256, 256)
            expected = model(image)
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            buffer.seek(0)
            restored = MultiStreamWaveletNetContext().eval()
            restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
            torch.testing.assert_close(restored(image), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
