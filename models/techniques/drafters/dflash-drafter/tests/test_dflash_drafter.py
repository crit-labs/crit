"""dflash-drafter on the host: its code mounts beside model-template's and registers what entry.json says it provides,
it reads a drafter's settings as the reference does, and its device head's elementwise steps (the norms slot's norms
and rotary positions, row-ops' convolution) give the rows of the torch forms. Its engine tests against the official implementations, on
tiny random checkpoints in two layouts, are the model plugin's that serves them (its tests/checkpoints.json lists
them: models/cache/*/tests/test_dflash_drafter.py)."""
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]
SHAPE = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)


def technique():
    from crit.models import mounted
    return mounted("dflash_drafter")


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = technique()
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_its_settings_are_the_reference_s(self):
        d = technique()
        second = d.settings(dict(SHAPE, layer_types=["sliding_attention"] * 2, sliding_window=5, is_causal=False,
                                 dflash_config={"block_size": 5, "mask_token_id": 4, "conv_kernel_size": 2,
                                                "conv_group_size": 8, "selector_top_k": 4,
                                                "input_embedding_scale": 1.25, "output_multiplier": 0.75,
                                                "final_logit_softcapping": 8.0}))
        self.assertEqual((second["block"], second["mask"], second["embed_scale"], second["multiplier"], second["cap"],
                          second["conv"], second["group"], second["top_k"]), (5, 4, 1.25, 0.75, 8.0, 2, 8, 4))
        # without is_causal a sliding layer is causal inside the block and a full one is not; is_causal decides else
        plain = d.settings(dict(SHAPE, layer_types=["sliding_attention", "full_attention"], sliding_window=6,
                                dflash_config={"block_size": 4, "mask_token_id": 3}))
        self.assertEqual([d.causal(plain, i) for i in range(2)], [True, False])
        self.assertEqual([d.causal(second, i) for i in range(2)], [False, False])
        self.assertEqual([d.window(plain, i) for i in range(2)], [6, 0])
        self.assertIsNone(plain["bridge"])

    def test_a_dspine_bridge_is_read_and_what_its_reference_does_not_serve_is_named(self):
        d = technique()
        config = dict(SHAPE, block_size=5, is_causal=True,
                      code_bridge_second_pass={"mode": "serial_table", "first_exact": 1, "head_topk": 4},
                      dflash_config={"mask_token_id": 4, "draft_block_causal": True,
                                     "selected_prefix_code_bridge": {"code_size": 16, "rank": 8, "eps": 1e-6},
                                     "selected_prefix_feature_layers": [1, 2], "selected_prefix_terminal": False,
                                     "selected_prefix_feature_write_mode": "independent",
                                     "selected_prefix_feature_writes": True,
                                     "selected_prefix_last_write_refine": {"head_topk": 4, "kind": "exact_sender"}})
        spine = d.settings(config)
        self.assertEqual((spine["block"], spine["bridge"]["active"], spine["bridge"]["head_topk"],
                          spine["bridge"]["problems"]), (5, (0, 1), 4, []))
        broken = json.loads(json.dumps(config))
        broken["dflash_config"]["selected_prefix_terminal"] = True
        broken["code_bridge_second_pass"]["head_topk"] = 8
        self.assertEqual(len(d.settings(broken)["bridge"]["problems"]), 2)


    def test_its_weights_are_priced_as_the_draft_encoding_holds_its_matrices(self):
        from types import SimpleNamespace
        d = technique()
        stored = {"layers.0.self_attn.q_proj.weight": ((64, 32), 2), "fc.weight": ((32, 128), 2),
                  "layers.0.input_layernorm.weight": ((32,), 2)}
        ck = SimpleNamespace(names=lambda: list(stored), shape=lambda name: stored[name][0],
                             nbytes=lambda name: stored[name][1] * stored[name][0][0] * (stored[name][0][1:] or (1,))[0],
                             headers={name: SimpleNamespace(name=name, dtype="BF16", shape=list(shape))
                                      for name, (shape, _) in stored.items()})
        drafter = object.__new__(d.DFlashDrafter)
        drafter.companion = SimpleNamespace(ck=ck, source=SimpleNamespace(quantization={}))
        priced = {}
        for encode in ("bf16", "fp8", "nvfp4", "auto"):
            drafter.m = SimpleNamespace(options={"mtp_encode": encode})
            priced[encode] = drafter.weight_bytes(ck, 0)
        matrices = 64 * 32 + 32 * 128
        self.assertEqual(priced["bf16"], 2 * matrices + 64)   # as stored: the norm's 32 BF16 elements
        self.assertEqual(priced["fp8"], matrices + 64)
        self.assertEqual(priced["nvfp4"], int(matrices * (0.5 + 1 / 16)) + 64)
        self.assertEqual(priced["auto"], priced["bf16"])

    def test_a_drafter_stored_in_nvfp4_is_read_and_priced_as_stored(self):
        """A published W4A16 NVFP4 drafter (ModelOpt: packed codes, an E4M3 scale a 16 columns, a global scale): its
        matrices are known as quantized, stacked by rows as stored (never cast to 16-bit values), fc's tap blocks
        reordered codes and scales alike, and its pass bytes priced as stored."""
        import tempfile
        from types import SimpleNamespace
        import torch
        from safetensors.torch import save_file
        import importlib
        d = technique()
        Companion = importlib.import_module(d.__name__.rsplit(".", 2)[0] + ".template.companion").Companion
        with tempfile.TemporaryDirectory() as folder:
            codes = {n: torch.randint(0, 255, (rows, 16), dtype=torch.uint8) for n, rows in
                     (("fc", 8), ("layers.0.self_attn.q_proj", 8), ("layers.0.self_attn.k_proj", 4))}
            tensors = {"layers.0.input_layernorm.weight": torch.ones(32, dtype=torch.bfloat16)}
            for n, c in codes.items():
                tensors[n + ".weight"] = c
                tensors[n + ".weight_scale"] = torch.rand(c.shape[0], 2).to(torch.float8_e4m3fn)
                tensors[n + ".weight_scale_2"] = torch.tensor(0.5 if "fc" in n else 0.25)
            save_file(tensors, f"{folder}/model.safetensors")
            quant = {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16}
            Path(folder, "config.json").write_text(json.dumps({"quantization_config": quant}), encoding="utf-8")
            companion = Companion(folder)
            stored = d.StoredMatrices(companion, None, "cpu")
            self.assertTrue(stored.quantized("fc.weight"))
            self.assertTrue(stored.quantized("layers.0.self_attn.q_proj.weight"))
            self.assertFalse(stored.quantized("layers.0.input_layernorm.weight"))
            fmt, qk = stored.stacked(["layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj"])
            self.assertEqual(fmt, "nvfp4")
            self.assertTrue(torch.equal(qk["weight"], torch.cat([codes["layers.0.self_attn.q_proj"],
                                                                 codes["layers.0.self_attn.k_proj"]])))
            self.assertEqual(list(qk["global_scale"].shape), [12])   # each row its matrix's global scale
            _, fc = stored.stacked(["fc"], ([1, 0], 2))   # two tap blocks of 16 columns, swapped
            self.assertTrue(torch.equal(fc["weight"], torch.cat([codes["fc"][:, 8:], codes["fc"][:, :8]], dim=1)))
            self.assertTrue(torch.equal(fc["scale"].view(torch.uint8), torch.cat(
                [tensors["fc.weight_scale"][:, 1:], tensors["fc.weight_scale"][:, :1]], dim=1).view(torch.uint8)))
            drafter = object.__new__(d.DFlashDrafter)
            drafter.companion, drafter.m = companion, SimpleNamespace(options={"mtp_encode": "bf16"})
            ck = companion.ck
            self.assertEqual(drafter.weight_bytes(ck, 0), sum(ck.nbytes(n) for n in ck.names()))
            companion.close()


class HeadStepTests(unittest.TestCase):
    """The device head's elementwise steps on a random DFlash 2 drafter: the context rows and the block pass through
    the head's operations (the norms slot's device form, here torch-norms' arithmetic; a convolution kernel standing
    in as the FP64 reference) against the same pass through the torch forms."""

    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        self.torch = torch

    def head(self, d, norms, freqs, fused, kernel):
        """DFlashHead's operations over stand-ins of what they read: the model's norms slot and row-ops."""
        from types import MethodType, SimpleNamespace

        class Apart:   # a norms slot without the call for a pair
            def __getattr__(self, name):
                if name == "rms_norm_rope_pair":
                    raise AttributeError(name)
                return getattr(norms, name)
        head = SimpleNamespace(torch=self.torch, freqs=freqs, rope_scale=1.0, ops=kernel, fused_conv=kernel is not None,
                               m=SimpleNamespace(norms=norms if fused else Apart()))
        for name in ("_rope", "_norm", "_norm_rope", "_norm_rope_pair", "_conv", "_ops"):
            setattr(head, name, MethodType(getattr(d.DFlashHead, name), head))
        head._mm = lambda x, w, prompt=False: x.float() @ w.float().T
        head._narrow = lambda x: x   # this product reads its rows in FP32
        return head

    def test_the_heads_steps_give_the_torch_forms_rows(self):
        import importlib
        import importlib.util
        from types import SimpleNamespace
        from unittest import mock
        torch, d = self.torch, technique()
        spec = importlib.util.spec_from_file_location(
            "torch_norms", HERE.parents[3] / "inference/techniques/norms/fused-norms/code/torch_norms.py")
        norms = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(norms)
        reference = importlib.import_module(d.__package__ + ".reference")
        cfg = d.settings(dict(SHAPE, layer_types=["sliding_attention"] * 2, sliding_window=5, is_causal=False,
                              dflash_config={"block_size": 5, "mask_token_id": 4, "conv_kernel_size": 2,
                                             "conv_group_size": 8, "selector_top_k": 4}))
        hidden, heads, kv, dim, b = cfg["hidden"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["block"]
        groups, taps, rows, g = hidden // cfg["group"], cfg["conv"], 3, torch.Generator().manual_seed(9)

        def rnd(*shape, scale=None):
            return torch.randn(*shape, generator=g) * (shape[-1] ** -0.5 if scale is None else scale)

        def weight(n):
            return 1.0 + rnd(n, scale=0.1)
        per = [{"input_layernorm.weight": weight(hidden), "post_attention_layernorm.weight": weight(hidden),
                "self_attn.q_norm.weight": weight(dim), "self_attn.k_norm.weight": weight(dim),
                "qkv": rnd((heads + 2 * kv) * dim, hidden), "kv": rnd(2 * kv * dim, hidden),
                "o": rnd(hidden, heads * dim), "gate_up": rnd(2 * 96, hidden), "down": rnd(hidden, 96),
                "attention_conv.kernel_projection.weight": rnd(2 * taps * groups, hidden),
                "attention_conv.base_kernel": rnd(2, taps, hidden, scale=0.3),
                "mlp_conv.kernel_projection.weight": rnd(2 * taps * groups, hidden),
                "mlp_conv.base_kernel": rnd(2, taps, hidden, scale=0.3)} for _ in range(cfg["layers"])]
        top = {"fc": rnd(hidden, 2 * hidden), "hidden_norm.weight": weight(hidden), "norm.weight": weight(hidden)}
        freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        group = heads // kv

        def attend(i, q, k, v):   # a stand-in that reads every q, k and v row
            return (q + (k + v).repeat_interleave(group, dim=2)).reshape(q.shape[0], q.shape[1], -1)
        taps_rows, positions = rnd(7, 2 * hidden, scale=1.0), torch.arange(40, 47)
        x, at = rnd(rows, b, hidden, scale=1.0), torch.arange(100, 100 + b)[None] + torch.arange(rows)[:, None] * 9
        plain = d.Ops(lambda x, w, prompt=False: x.float() @ w.float().T,
                      lambda x, positions: d.rotate(x, positions, freqs, 1.0), attend)
        want = d.context(per, top, cfg, taps_rows, positions, plain), d.block(per, top, cfg, x, at, plain)
        kernel = SimpleNamespace(dynamic_conv=lambda *a: reference.dynamic_conv(*a).float())
        for fused, conv in ((True, kernel), (False, None)):
            with self.subTest(fused=fused):
                head = self.head(d, norms, freqs, fused, conv)
                with mock.patch.object(norms, "rms_norm_rope_pair", wraps=norms.rms_norm_rope_pair) as pairs, \
                        mock.patch.object(norms, "rms_norm", wraps=norms.rms_norm) as normed:
                    found = d.context(per, top, cfg, taps_rows, positions, head._ops())
                    rows_found = d.block(per, top, cfg, x, at, head._ops(attend))
                self.assertEqual(pairs.call_count, cfg["layers"] if fused else 0)   # a layer's q and k in one call
                self.assertEqual(normed.call_count, 2 + 2 * cfg["layers"])          # every RMS norm the slot's
                for (k, v), (want_k, want_v) in zip(found, want[0]):
                    torch.testing.assert_close(k, want_k, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(v, want_v, atol=1e-5, rtol=1e-5)
                self.assertEqual(rows_found.dtype, torch.float32)
                torch.testing.assert_close(rows_found, want[1], atol=1e-4, rtol=1e-4)

    def test_the_torch_convolution_is_its_reference(self):
        import importlib
        torch, d = self.torch, technique()
        reference = importlib.import_module(d.__package__ + ".reference")
        g = torch.Generator().manual_seed(4)
        h, base = torch.randn(3, 6, 64, generator=g), torch.randn(3, 64, generator=g)
        dynamic = torch.randn(3, 6, 2, 3, 8, generator=g)[:, :, 1]
        found = d.dynamic_conv(h, dynamic, base, 8)
        torch.testing.assert_close(found.double(), reference.dynamic_conv(h, dynamic, base, 8), atol=2e-5, rtol=2e-5)
        self.assertTrue(torch.equal(found[:, :1], (base[0] + dynamic[:, :1, 0].repeat_interleave(8, -1)) * h[:, :1]))


if __name__ == "__main__":
    unittest.main()
