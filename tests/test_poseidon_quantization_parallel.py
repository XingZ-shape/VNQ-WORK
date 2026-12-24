import copy
import sys
import types
import unittest
from unittest import mock

import torch
from torch import nn

from pcjc_exp.poseidon_l.quantization import (
    install_switchable_quant_wrappers,
    quant_params,
    quant_wrappers,
    set_uniform_bits_for_scope,
)


class TinyPoseidonLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(4, 8, kernel_size=1)
        self.block = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        return x

    def derivative_dict(self, xt, max_order):
        return {"u": xt[:, :1]}


class PoseidonQuantizationParallelTests(unittest.TestCase):
    def test_all_scope_wraps_every_supported_module(self):
        model = TinyPoseidonLike()

        infos = install_switchable_quant_wrappers(
            model,
            scope="all",
            quantize_first=True,
            quantize_last=True,
            max_layers=None,
        )

        self.assertEqual([info.name for info in infos], ["stem", "block.0", "block.2"])
        self.assertEqual(len(quant_wrappers(model)), 3)

    def test_partial_qat_scope_only_activates_matching_wrappers(self):
        model = TinyPoseidonLike()
        install_switchable_quant_wrappers(
            model,
            scope="all",
            quantize_first=True,
            quantize_last=True,
            max_layers=None,
        )

        active = set_uniform_bits_for_scope(model, "block.0", bits=4, activation_bits=8)
        wrappers = {w.qualified_name: w for w in quant_wrappers(model)}

        self.assertEqual(active, 1)
        self.assertTrue((wrappers["block.0"].bits_per_channel == 4).all())
        self.assertEqual(wrappers["block.0"].activation_bits, 8)
        self.assertTrue((wrappers["stem"].bits_per_channel == 32).all())
        self.assertEqual(wrappers["stem"].activation_bits, 32)
        self.assertTrue((wrappers["block.2"].bits_per_channel == 32).all())
        self.assertEqual(quant_params(model, include_activation=True), [wrappers["block.0"].log_alpha, wrappers["block.0"].act_log_alpha])

    def test_poseidon_sensitivity_only_thaws_quant_weights_temporarily(self):
        from pcjc_exp.poseidon_l.pcjc_quant import estimate_channel_sensitivity_and_directions

        class TinySignal(nn.Module):
            def __init__(self):
                super().__init__()
                self.extra = nn.Parameter(torch.ones(()))
                self.recovery = nn.Linear(2, 1, bias=False)

            def forward(self, x):
                return self.recovery(x).reshape(-1)

        model = TinySignal()
        install_switchable_quant_wrappers(
            model,
            scope="all",
            quantize_first=True,
            quantize_last=True,
            max_layers=None,
        )
        wrappers = quant_wrappers(model)
        model.extra.requires_grad_(True)
        wrappers[0].weight.requires_grad_(False)
        seen = []

        def signal():
            seen.append({name: p.requires_grad for name, p in model.named_parameters()})
            return model(torch.ones(2, 2))

        estimate_channel_sensitivity_and_directions(
            model,
            signal_fn=signal,
            hutchinson_samples=1,
            lowrank_rank=0,
        )

        self.assertFalse(seen[0]["extra"])
        self.assertTrue(seen[0]["recovery.module.weight"])
        self.assertTrue(model.extra.requires_grad)
        self.assertFalse(wrappers[0].weight.requires_grad)

    def test_custom_adapter_methods_survive_parallel_wrapper(self):
        from pcjc_exp.poseidon_l.parallel import MaybeDataParallel

        model = MaybeDataParallel(TinyPoseidonLike(), enabled=True, device_ids=[0, 1])

        self.assertTrue(hasattr(model, "derivative_dict"))
        out = model.derivative_dict(torch.ones(3, 2), 2)
        self.assertEqual(tuple(out["u"].shape), (3, 1))

    def test_gpu_id_parser_and_cpu_fallback(self):
        from pcjc_exp.poseidon_l.parallel import maybe_data_parallel, parse_gpu_ids, unwrap_model

        self.assertEqual(parse_gpu_ids("0, 2,3"), [0, 2, 3])
        wrapped, info = maybe_data_parallel(TinyPoseidonLike(), mode="data_parallel", gpu_ids="0,1")

        self.assertIs(unwrap_model(wrapped), wrapped.module)
        if not torch.cuda.is_available():
            self.assertFalse(info["active"])
            self.assertEqual(info["active_gpu_ids"], [])
        self.assertEqual(info["requested_gpu_ids"], [0, 1])

    def test_swinv2_attention_compat_patch_is_dataparallel_safe(self):
        from pcjc_exp.poseidon_l.adapter import _patch_scot_transformers_compat

        class FakeSwinv2Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = nn.Parameter(torch.ones(1))

            def forward(self, hidden_states, attention_mask=None, output_attentions=False):
                return hidden_states + self.bias

        class FakeScotModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = FakeSwinv2Attention()

        transformers_mod = types.ModuleType("transformers")
        transformers_mod.__path__ = []
        models_mod = types.ModuleType("transformers.models")
        models_mod.__path__ = []
        swinv2_mod = types.ModuleType("transformers.models.swinv2")
        swinv2_mod.__path__ = []
        modeling_mod = types.ModuleType("transformers.models.swinv2.modeling_swinv2")
        modeling_mod.Swinv2Attention = FakeSwinv2Attention

        fake_modules = {
            "transformers": transformers_mod,
            "transformers.models": models_mod,
            "transformers.models.swinv2": swinv2_mod,
            "transformers.models.swinv2.modeling_swinv2": modeling_mod,
        }
        model = FakeScotModel()

        with mock.patch.dict(sys.modules, fake_modules):
            _patch_scot_transformers_compat(model)

        self.assertTrue(getattr(FakeSwinv2Attention, "_pcjc_forward_compat_patched"))
        self.assertNotIn("forward", model.attention.__dict__)
        self.assertIs(model.attention.forward.__self__, model.attention)

        replica = copy.copy(model.attention)
        self.assertIs(replica.forward.__self__, replica)
        out = replica(torch.ones(1), head_mask=torch.ones(1))
        self.assertTrue(torch.equal(out, torch.full((1,), 2.0)))

    def test_teacher_checkpoint_restore_maps_quant_wrapper_module_names(self):
        from pcjc_exp.poseidon_l.experiment import _restore_selected_trainable_state

        class Plain(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Linear(2, 1)

        class Wrapped(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Module()
                self.block.module = nn.Linear(2, 1)

        wrapped = Wrapped()
        _restore_selected_trainable_state(
            wrapped,
            {
                "block.weight": torch.full_like(wrapped.block.module.weight, 3.0),
                "block.bias": torch.full_like(wrapped.block.module.bias, 4.0),
            },
        )
        self.assertTrue(torch.equal(wrapped.block.module.weight, torch.full_like(wrapped.block.module.weight, 3.0)))
        self.assertTrue(torch.equal(wrapped.block.module.bias, torch.full_like(wrapped.block.module.bias, 4.0)))

        plain = Plain()
        _restore_selected_trainable_state(
            plain,
            {
                "block.module.weight": torch.full_like(plain.block.weight, 5.0),
                "block.module.bias": torch.full_like(plain.block.bias, 6.0),
            },
        )
        self.assertTrue(torch.equal(plain.block.weight, torch.full_like(plain.block.weight, 5.0)))
        self.assertTrue(torch.equal(plain.block.bias, torch.full_like(plain.block.bias, 6.0)))

    def test_require_fp32_teacher_rejects_fp16_before_backend_load(self):
        from pcjc_exp.config import parse_args
        from pcjc_exp.poseidon_l.experiment import run_poseidon_l_experiment

        args = parse_args(
            [
                "--config",
                "none",
                "--model_backend",
                "poseidon_l",
                "--equation",
                "navier_stokes2d",
                "--methods",
                "pde_qat",
                "--poseidon_dtype",
                "fp16",
                "--require_fp32_teacher",
            ]
        )

        with self.assertRaisesRegex(ValueError, "requires --poseidon_dtype float32"):
            run_poseidon_l_experiment(args)


if __name__ == "__main__":
    unittest.main()
