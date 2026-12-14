import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the pinned PyTorch experiment environment")
class MechanismTests(unittest.TestCase):
    def test_lora_first_order_and_frobenius_alignment(self):
        import torch
        from src.mechanisms.geometry import effective_delta, factor_cosine, factor_inner, first_order_margin

        before_a = torch.tensor([[1., 2.]])
        before_b = torch.tensor([[1.], [0.]])
        after_a = torch.tensor([[3., 1.]])
        after_b = torch.tensor([[2.], [1.]])
        b, a = effective_delta(before_a, before_b, after_a, after_b, 0.5)
        dense = (after_b @ after_a - before_b @ before_a) * 0.5
        torch.testing.assert_close(b @ a, dense)
        self.assertAlmostEqual(factor_inner(b, a, b, a).item(), dense.square().sum().item())
        self.assertAlmostEqual(factor_cosine(b, a, -b, a).item(), -1.)
        data = torch.tensor([[[1., 2.], [0., 5.]]])
        grad = torch.tensor([[[3., 4.], [1., 2.]]])
        torch.testing.assert_close(first_order_margin(a, b, data, grad, token_mask=torch.tensor([[True, False]])),
                                   ((data @ dense.T) * grad)[:, 0].sum(-1))

    def test_exact_and_first_order_patching_agree_in_linear_model(self):
        import torch
        from src.mechanisms.patching import activation_gradients, attribution_patch, capture_activations, exact_patch

        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1)).requires_grad_(False)
        data = torch.tensor([[[1., 0.], [2., 1.]], [[0., 1.], [3., 2.]]])
        forward = lambda m: m(data).sum(dim=(1, 2))
        _, captured = capture_activations(model, forward, ["0"])
        donors = {"0": captured["0"] + 1}
        mask = {"0": torch.tensor([[True, False], [False, True]])}
        original, predicted = attribution_patch(model, forward, donors, mask)
        exact = exact_patch(model, forward, donors, mask)
        torch.testing.assert_close(exact - original, predicted["0"])
        _, _, inputs = activation_gradients(model, forward, ["0"], include_inputs=True)
        torch.testing.assert_close(inputs["0"], data)
        torch.testing.assert_close(forward(model), original)

    def test_online_null_projection_survives_adamw_and_export(self):
        import torch
        from src.mechanisms.geometry import projection_energy, subspace
        from src.mitigation.null_lora import constrain_online, materialize, null_project

        basis = subspace(torch.tensor([[1., 1., 0.]]), 1)
        layer = torch.nn.Linear(2, 3, bias=False)
        constrain_online(layer, basis)
        optimizer = torch.optim.AdamW(layer.parameters(), lr=0.03)
        for _ in range(2):
            optimizer.zero_grad()
            layer(torch.tensor([[1., 2.]])).sum().backward()
            optimizer.step()
            torch.testing.assert_close(basis.T @ layer.weight, torch.zeros(1, 2), atol=1e-6, rtol=0)
        expected = layer.weight.detach().clone()
        materialize(layer)
        torch.testing.assert_close(layer.weight, expected)
        torch.testing.assert_close(null_project(layer.weight, basis), expected)
        self.assertLess(projection_energy(layer.weight.T, basis).item(), 1e-8)

    def test_matrix_free_jacobian_matches_dense_projection_for_rank_deficiency(self):
        import torch
        from src.mitigation.behavioral_jacobian import project_update

        matrix = torch.tensor([[1., 2., 0., 1.], [2., 4., 0., 2.], [1., 0., 1., -1.]], dtype=torch.float64)
        values = torch.zeros(4, dtype=torch.float64)
        step = torch.tensor([1., 4., 2., 3.], dtype=torch.float64)
        projection, details = project_update(lambda params: matrix @ params, values, step)
        torch.testing.assert_close(projection, step - matrix.T @ torch.linalg.pinv(matrix @ matrix.T) @ matrix @ step)
        self.assertEqual(details["rank"], 2)
        self.assertLess(details["residual_norm"], 1e-8)

    def test_jacobian_step_preserves_calibration_and_uses_adamw_state(self):
        import torch
        from src.mitigation.behavioral_jacobian import CalibratedAdamWStep

        model = torch.nn.Linear(3, 1, bias=False)
        calibration = torch.tensor([[1., 1., 0.]])
        optimization = torch.tensor([[1., 0., 1.]])
        initial = model(calibration).detach()
        initial_utility = model(optimization).item()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        projector = CalibratedAdamWStep(lambda m: m(calibration).view(-1), refresh_interval=2)
        for step in range(1, 4):
            optimizer.zero_grad()
            model(optimization).sum().backward()
            metrics = projector(model, optimizer, list(model.parameters()), step)
            self.assertLess(metrics["residual_norm"], 1e-6)
            torch.testing.assert_close(model(calibration), initial)
        self.assertLess(model(optimization).item(), initial_utility)
        self.assertEqual(optimizer.state[model.weight]["step"].item(), 3)

    def test_stitch_replaces_bfloat16_residual_exactly(self):
        import torch
        from src.mechanisms.patching import stitch_residual

        class Model(torch.nn.Module):
            def __init__(self, prefix):
                super().__init__()
                self.register_buffer("prefix", torch.tensor(prefix, dtype=torch.bfloat16))
                self.layer = torch.nn.Identity()

            def forward(self):
                return self.layer(self.prefix)

        donor = Model([[[0.25], [0.5]]])
        recipient = Model([[[8192.], [4096.]]])
        actual = stitch_residual(donor, recipient, lambda model: model(), "layer", torch.tensor([[True, False]]))
        expected = torch.tensor([[[0.25], [4096.]]], dtype=torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

