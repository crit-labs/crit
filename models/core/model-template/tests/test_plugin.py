"""The models core on the host: every finished model plugin's layout is well formed, its manifest declares the options
compose() reads with the same defaults, a layout naming what no technique gives is refused, prompt spans follow the
timed cost model within the budget and the room, and row groups multiply each prompt chunk alone and one-token rows
in calls of at most invariant_rows."""
import functools
import importlib
import json
import os
import sys
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from crit_plugins.testing import PluginTestCase

HERE = Path(__file__).resolve().parents[1]


def template(name):
    """A module of the core's code, imported as a model plugin imports it (its code/ folder the source `template`)."""
    from crit_plugins.assemble import plugin_package
    from crit_plugins.manifest import load_manifest
    return importlib.import_module(f"{plugin_package(load_manifest(HERE)).__name__}.template.{name}")


class LayoutTests(PluginTestCase):
    def test_the_layout_of_every_model_plugin_that_extends_this_core_checks(self):
        checked = 0
        for manifest in self.registry():
            if (manifest.get("extends") or {}).get("id") != "model-template":
                continue
            # checked in the plugin's own package: the core's techniques and the plugin's own (a family's pieces)
            from crit_models.plugin import layout
            self.assertIn("mixers", layout(manifest["folder"]))   # a problem raises with its name
            checked += 1
        self.assertTrue(checked or not (HERE.parents[1] / "cache").is_dir())   # crit's library holds some

    def test_the_manifest_declares_composes_options_with_its_defaults(self):
        compose = template("compose")
        manifest = json.loads((HERE / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual({k: v["default"] for k, v in manifest["options"].items()}, compose.DEFAULTS)
        self.assertEqual(manifest["fills"], [])   # a core: model plugins extend it, no engine selects it

    def test_a_load_without_memory_for_every_prompt_mark_keeps_fewer(self):
        model = template("model")

        class Load(model.ComposedModel):
            def __init__(self, marks, concurrency=1):
                self.kept, self.sequences, self.tried = 1, concurrency + 1, []
                self.keep_marks(marks)

            def _state_bytes(self, linear):
                return self.state_sequences * 10

            def _place_groups(self, tensors, free):
                self.tried.append(tensors["states"])
                if sum(tensors.values()) > free:
                    raise MemoryError("no room")
                return dict.fromkeys(tensors, "device")

        def placed(marks, free, **kwargs):
            load = Load(marks, **kwargs)
            load._place_with_marks({"weights": 100, "states": load._state_bytes([0])}, free, [0])
            return load.prompt_marks, load.state_sequences
        self.assertEqual(placed(6, 210), (6, 11))
        self.assertEqual(placed(6, 195), (4, 9))
        self.assertEqual(placed(6, 120), (2, 2))          # as without the option
        with self.assertRaises(MemoryError):
            placed(6, 119)
        with self.assertRaises(MemoryError):              # the requests' own sequences are never given up
            placed(4, 210, concurrency=15)

    def test_the_draft_layers_precision_on_auto_follows_the_quality_mode(self):
        from crit_plugins import kernels
        shape, compose = template("shape"), template("compose")
        self.addCleanup(kernels.use_quality_mode, None)
        for mode, want in (("speed", ("nvfp4", "fp8:row")), ("preserve", ("bf16", "bf16")), (None, ("bf16", "bf16"))):
            with self.subTest(mode=mode):
                kernels.use_quality_mode(mode)
                found = shape.precision(compose.DEFAULTS)
                self.assertEqual((found["mtp_encode"], found["mtp_kv"]), want)
                self.assertEqual(found["kv"], "auto")   # resolved with the checkpoint's KV scales (Shape)
                set_ = shape.precision({**compose.DEFAULTS, "mtp_encode": "fp8", "mtp_kv": "bf16"})
                self.assertEqual((set_["mtp_encode"], set_["mtp_kv"]), ("fp8", "bf16"))   # an option set is that way

    def test_in_speed_with_exactness_relaxed_no_kv_pages_are_16_bit(self):
        # The rule (docs/PLUGINS.md#precision): KV pages 8 bits at most in speed with exactness relaxed. The target's
        # pages (kv) and the draft layer's (mtp_kv) set to bf16 are refused naming the option; auto never takes it.
        from crit_plugins import kernels
        shape, compose = template("shape"), template("compose")
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        kernels.use_quality_mode("speed")
        kernels.use_exactness("relaxed")
        self.assertEqual(shape.precision(compose.DEFAULTS)["mtp_kv"], "fp8:row")
        with self.assertRaisesRegex(ValueError, "mtp_kv bf16.*8 bits at most"):
            shape.precision({**compose.DEFAULTS, "mtp_kv": "bf16"})
        with self.assertRaisesRegex(ValueError, "kv bf16.*8 bits at most"):
            shape.kv_pages("bf16", scales=False)
        self.assertEqual(shape.kv_pages("auto", scales=False), "fp8:row")
        self.assertEqual(shape.kv_pages("auto", scales=True), "fp8")
        self.assertEqual(shape.kv_pages("int8", scales=False), "int8")
        kernels.use_exactness("strict")
        self.assertEqual(shape.kv_pages("bf16", scales=False), "bf16")
        self.assertEqual(shape.precision({**compose.DEFAULTS, "mtp_kv": "bf16"})["mtp_kv"], "bf16")

    def test_the_draft_encodings_auto_takes_only_what_the_projections_plugin_makes(self):
        # A BF16 checkpoint served by a projections plugin that re-encodes nothing (projections-dense) in speed: auto
        # keeps the drafter's matrices as stored rather than asking a re-encoding the plugin refuses (the load used to
        # fail). It asks the slot's facts (projections:draft-<encoding>, each projections plugin's own tests hold its
        # declaration to its load()), never a plugin's or a checkpoint's name.
        from crit_plugins import kernels
        shape, compose = template("shape"), template("compose")
        self.addCleanup(kernels.use_quality_mode, None)
        both = ("rounds:projections", "projections:draft-nvfp4", "projections:draft-fp8")
        for mode in ("speed", "preserve", None):
            kernels.use_quality_mode(mode)
            for made, want in (((), "bf16"), (("rounds:projections",), "bf16"), (both, "nvfp4"),
                               (("projections:draft-fp8",), "fp8")):
                with self.subTest(mode=mode, made=made):
                    facts = lambda slot, made=made: made if slot == "projections" else ("projections:draft-nvfp4",)
                    found = shape.precision(compose.DEFAULTS, facts)
                    self.assertEqual(found["mtp_encode"], want if mode == "speed" else "bf16")
                    self.assertEqual(found["mtp_kv"], "fp8:row" if mode == "speed" else "bf16")   # its own rule
                    for asked in ("nvfp4", "bf16"):   # an option set is passed on (a plugin that cannot refuses it)
                        self.assertEqual(shape.precision({**compose.DEFAULTS, "mtp_encode": asked}, facts)
                                         ["mtp_encode"], asked)

    def test_a_layout_naming_an_unknown_block_or_key_is_refused(self):
        compose = template("compose")
        layout = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "lstm"}}, "colour": 1,
                  "residual": {"block": "braid"}}
        problems = compose.check(layout)
        self.assertTrue(any("unknown keys colour" in p for p in problems), problems)
        self.assertTrue(any("mixers.full_attention names a block" in p for p in problems), problems)
        otherwise = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention", "otherwise": "lstm"}}}
        self.assertTrue(any("mixers.full_attention.otherwise" in p for p in compose.check(otherwise)))
        self.assertTrue(any("residual names how blocks join" in p for p in problems), problems)
        del layout["colour"]   # the plugin's own techniques, which compose() takes beside the library's
        self.assertEqual(compose.check(layout, blocks={"lstm": object}, residuals={"braid": object}), [])

    def test_a_mixers_window_is_a_count_of_positions_or_the_config_key_that_holds_it(self):
        from types import SimpleNamespace
        compose, shape = template("compose"), template("shape")
        for window, valid in ((128, True), (0, True), ("sliding_window", True), (-1, False), (1.5, False),
                              ("", False), (True, False)):
            layout = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention", "window": window}}}
            self.assertEqual(not compose.check(layout), valid, window)
        defaults = {"compress_window": 64}
        for config, spec, want in (({"local_window": 96}, {"window": "local_window"}, 96),
                                   ({}, {"window": "compress_window"}, 64), ({}, {"window": 32}, 32), ({}, {}, 0)):
            stand_in = SimpleNamespace(_layer_spec=lambda layer, spec=spec: spec, kinds=["full_attention"],
                                       setting=lambda key, c=config: c.get(key, defaults.get(key)))
            stand_in.window_of = functools.partial(shape.Shape.window_of, stand_in)
            self.assertEqual(shape.Shape._window(stand_in, 0), want, spec)
        stand_in.setting, stand_in._layer_spec = (lambda key: None), (lambda layer: {"window": "missing"})
        with self.assertRaisesRegex(ValueError, "config's missing"):
            shape.Shape._window(stand_in, 0)

    def test_a_swiglu_whose_gate_takes_caps_computes_the_tables_formula(self):
        # mlp_clamp (a clamped SwiGLU in the experts and the MLPs) and expert_caps give the model an activation with
        # caps; the dense MLP block (a shared expert's too) computes it by crit_plugins.primitives' formula
        import torch
        from types import SimpleNamespace
        from crit_plugins.primitives import gate_product
        compose = template("compose")
        base = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention"}}}
        self.assertEqual(compose.check({**base, "mlp_clamp": "swiglu_limit"}), [])
        swiglu = template("blocks").library()[0]["swiglu"]
        g = torch.Generator().manual_seed(0)
        h, gate_up, down = (torch.randn(*shape, generator=g) for shape in ((3, 16), (16, 64), (32, 16)))
        ctx = SimpleNamespace(mm=lambda x, w, **_: x @ w)
        for activation, caps in (("clamped_silu", (1.0, 2.0)), ("softcapped_silu", (4.0, 25.0))):
            block = object.__new__(swiglu)
            block.m, block.gate_up, block.down = SimpleNamespace(activation=activation, caps=caps), gate_up, down
            both = h @ gate_up
            want = gate_product(activation, both[:, :32], both[:, 32:], caps) @ down
            self.assertTrue(torch.equal(block.forward(h, ctx), want), activation)

    def test_the_core_alone_composes_no_model(self):
        compose = template("compose")
        with self.assertRaisesRegex(ValueError, "the core a model plugin extends"):
            compose.layout_of(None)
        with self.assertRaisesRegex(ValueError, "the core a model plugin extends"):
            compose.layout_of(compose.LAYOUT)   # a layout lies in a model plugin's folder


class OwnTechniqueTests(PluginTestCase):
    """A model plugin's own techniques (code in its own folder that its manifest mounts as sources, a family's pieces
    in its finished model plugin) mount beside the core's: the core's library() gives their blocks and drafters, a
    layout may name them, and a name a library technique gives already is refused."""

    def plugin(self, root, technique):
        import tempfile
        folder = Path(tempfile.mkdtemp(dir=root)) / "family-model"
        (folder / "techniques" / "mine" / "code").mkdir(parents=True)
        (folder / "techniques" / "mine" / "code" / "mine.py").write_text(technique, encoding="utf-8")
        manifest = {"schema": "crit-plugin-v1", "id": "family-model", "title": "a family's model plugin",
                    "fills": ["model"], "needs": [["model_type:family"]], "devices": ["cpu"],
                    "sources": {"core": Path(os.path.relpath(HERE, folder)).as_posix(), "mine": "techniques/mine/code"}, "extends": "core",
                    "entry": "plugin.py:create"}
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "plugin.py").write_text("def create(context, options, parts):\n    return None\n", encoding="utf-8")
        from crit_plugins.assemble import plugin_package
        from crit_plugins.manifest import load_manifest
        package = plugin_package(load_manifest(folder)).__name__
        return importlib.import_module(f"{package}.core.template.blocks"), \
            importlib.import_module(f"{package}.core.template.compose")

    def test_its_blocks_and_drafters_mount_beside_the_cores(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            blocks, compose = self.plugin(root, "class Own:\n    pass\n\n\nclass Drafts:\n    pass\n\n\n"
                                                "BLOCKS = {'own-block': Own}\nDRAFTERS = {'own-drafter': Drafts}\n")
            found, joins, drafts = blocks.library()
            self.assertIn("own-block", found)
            self.assertIn("attention", found)   # the core's own techniques beside it
            self.assertIn("own-drafter", drafts)
            self.assertEqual(set(blocks.own_sources()[1]), {"mine"})
            layout = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "own-block"}},
                      "draft": {"block": "own-drafter", "prefix": "mtp."}}
            self.assertEqual(compose.check(layout), [])

    def test_a_name_a_library_technique_gives_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            blocks, _ = self.plugin(root, "class Mine:\n    pass\n\n\nBLOCKS = {'attention': Mine}\n")
            with self.assertRaisesRegex(ValueError, "two techniques give the block attention"):
                blocks.library()

    def test_the_residuals_a_plugin_gives_compose_are_its_own_beside_the_librarys(self):
        # what the Manifest harness reads where a layout's residual is the plugin's own (it took only the library's)
        import tempfile
        from crit_plugins.assemble import load_module
        from crit_plugins.manifest import load_manifest
        with tempfile.TemporaryDirectory() as root:
            _, compose = self.plugin(root, "")
            folder = next(Path(root).rglob("family-model"))
            (folder / "layout.json").write_text(json.dumps(
                {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention"}},
                 "residual": {"block": "braid"}}), encoding="utf-8")
            (folder / "plugin.py").write_text(
                "from pathlib import Path\nfrom .core.template.compose import model_plugin\n\n\nclass Braid:\n"
                "    pass\n\n\nresolve, memory, create = model_plugin(Path(__file__).resolve().parent, "
                "residuals={'braid': Braid})\n", encoding="utf-8")
            load_module(load_manifest(folder))
            self.assertEqual(list(compose.plugin_residuals(folder)), ["braid"])
            self.assertNotIn("braid", compose.library()[1])

    def test_the_core_alone_mounts_no_plugins_own_techniques(self):
        self.assertEqual(template("blocks").own_sources()[1], {})


class CompanionTests(PluginTestCase):
    """A companion drafter (companion.py): the folder the option names, else the one beside the checkpoint that holds
    the layout's companion model_type and fits the model, nearest first; two that fit at one level are refused."""

    class Drafter:
        @staticmethod
        def fits(config, shape):
            return None if config.get("backbone_hidden_size") == shape.hidden else "reads another width"

    class Shape:
        hidden = 64

    SPEC = {"block": "own-drafter", "companion": "own_assistant"}

    def folder(self, path, model_type="own_assistant", width=64):
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps({"model_type": model_type, "backbone_hidden_size": width}),
                                          encoding="utf-8")
        return path

    def find(self, checkpoint, given=""):
        return template("companion").find(self.SPEC, checkpoint, given, self.Drafter, self.Shape)

    def test_the_folder_beside_the_checkpoint_that_fits(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model = self.folder(root / "model", "own")
            self.folder(root / "wide-assistant", width=128)        # another model's drafter
            self.folder(root / "other", "something_else")
            self.folder(model / "inside")                          # never the checkpoint's own folder
            self.assertIsNone(self.find(model))
            fits = self.folder(root / "assistant")
            self.assertEqual(self.find(model).folder.resolve(), fits.resolve())
            self.folder(root / "second")
            with self.assertRaisesRegex(ValueError, "2 own_assistant drafters fit"):
                self.find(model)

    def test_a_snapshot_folder_one_level_up_and_the_option_first(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model = self.folder(root / "repo-model" / "rev1", "own")
            fits = self.folder(root / "repo-assistant" / "rev2")
            self.assertEqual(self.find(model).folder.resolve(), fits.resolve())
            given = self.folder(root / "elsewhere" / "named")
            self.assertEqual(self.find(model, str(given)).folder, given)
            with self.assertRaisesRegex(ValueError, "holds no own_assistant checkpoint"):
                self.find(model, str(model))
            with self.assertRaisesRegex(ValueError, "reads another width"):
                self.find(model, str(self.folder(root / "wide", width=128)))
            self.assertIsNone(self.find(None))                     # a load without a folder: the option only

    def test_a_layout_names_a_companion_or_a_stored_draft_block(self):
        compose = template("compose")
        base = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention"}}}
        self.assertTrue(compose.check({**base, "draft": {"block": "mtp", "companion": "own_assistant"}}))
        self.assertTrue(compose.check({**base, "draft": {"block": "mtp"}}))
        self.assertEqual(compose.check({**base, "draft": {"block": "block-drafter", "prefix": "mtp."}}), [])
        self.assertEqual(compose.check({**base, "draft": {"block": "block-drafter", "companion": "own_assistant"}}), [])

    def test_a_published_hidden_state_drafter_is_described_by_cores_reader_with_its_format(self):
        import tempfile
        from types import SimpleNamespace
        companion = template("companion")
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dflash = self.folder(root / "dflash", "qwen3")
            config = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "num_hidden_layers": 2,
                      "dflash_config": {"block_size": 4, "mask_token_id": 7, "target_layer_ids": [0, 2]}}
            (dflash / "config.json").write_text(json.dumps(config), encoding="utf-8")
            found = companion.published(dflash, [["^x\\.", ""]], target_layers=4)
            self.assertEqual((found.drafter.format, found.drafter.taps, found.names), ("dflash2", (1, 3), [["^x\\.", ""]]))
            self.assertIsNone(companion.published(self.folder(root / "assistant")))   # no hidden-state drafter
            self.assertIsNone(companion.published(root / "missing"))
            with self.assertRaisesRegex(ValueError, "reach past"):                    # Core's reader's bound
                companion.published(dflash, target_layers=2)
        # tap k is the row on entry to layer application k; the last layer's output is no row the core keeps
        self.assertEqual(companion.entry_taps(SimpleNamespace(taps=(0, 1, 3)), 4), (0, 1, 3))
        with self.assertRaisesRegex(ValueError, "last layer's output"):
            companion.entry_taps(SimpleNamespace(taps=(1, 4)), 4)

    def test_a_layouts_companions_name_a_releases_spelling_per_format(self):
        compose = template("compose")
        base = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention"}}}
        self.assertEqual(compose.check({**base, "companions": {"dflash": {"names": [["^a\\.", "b."]]}}}), [])
        self.assertTrue(compose.check({**base, "companions": {"dflash": {"rules": []}}}))
        self.assertTrue(compose.check({**base, "companions": [["^a\\.", "b."]]}))

    def test_a_layouts_unread_declarations_name_a_pattern_and_a_reason(self):
        compose = template("compose")
        base = {"schema": compose.SCHEMA, "mixers": {"full_attention": {"block": "attention"}}}
        scale = {"names": "^layers\\.\\d+\\.q_proj\\.input_scale$", "beside": "F8_E4M3", "reason": "per-row scaling"}
        self.assertEqual(compose.check({**base, "unread": [scale]}), [])
        self.assertEqual(compose.check({**base, "unread": [{"names": "^lm_head\\.input_scale$", "reason": "r"}]}), [])
        for bad in ({"names": "^a\\."}, {"names": "^a\\.", "reason": ""}, {"names": "(", "reason": "r"},
                    {**scale, "when": "always"}):
            self.assertTrue(any("unread" in p for p in compose.check({**base, "unread": [bad]})), bad)
        self.assertTrue(compose.check({**base, "unread": scale}))   # a list of declarations, not one


class DraftCacheTests(PluginTestCase):
    """A drafter technique's cache (draft_cache.FeatureCache): a prompt's chunks into its session, the session into a
    round slot, then each round's committed columns from the kept feature rows; every layer reads each position's row
    back, a ring layer any window of up to its ring as one span."""

    def test_prompt_chunks_seeding_and_catch_up_keep_every_position(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        from types import SimpleNamespace
        d = template("draft_cache")

        class Cache(d.FeatureCache):
            def cache_rows(self, taps, positions, prompt=False, tokens=None):   # its feature, then its position
                k = (taps[:, :1] + 0 * positions[:, None]).to(torch.bfloat16)[:, None, :].expand(-1, 1, 2)
                v = positions.to(torch.bfloat16)[:, None, None].expand(-1, 1, 2)
                return [(k, v), (k, v)]

        tokens, r = 64, 9
        cache = Cache(torch, torch.device("cpu"), 2, 4, 3, 1, 2, [0, r], tokens)
        session = SimpleNamespace(prompt=list(range(30)))
        hidden = torch.arange(30, dtype=torch.float32)[:, None].expand(30, 3)
        for first in range(0, 30, 8):   # the prompt's chunks, its feature rows the positions
            count = min(8, 30 - first)
            cache.prompt([(session, first, count, 0)], hidden[first:first + count])
        # what a session's rows take, all made at its first chunk: the bytes the model's step_bytes adds to a chunk's
        self.assertEqual(sum(t.numel() * t.element_size() for rows in session.draft_rows for t in rows),
                         cache.session_bytes(len(session.prompt)))
        cache.seed_session(1, session)
        self.assertIsNone(session.draft_rows)

        def window_reads_back(frontier):   # a ring holds its last r positions: any window of them, as one span
            for first in range(frontier - r, frontier):
                last = torch.tensor([frontier - 1])
                a, b = d.span(r, torch.tensor([first]), last)
                self.assertTrue(torch.equal(cache.v[1][1, 0, int(a):int(b) + 1, 0].float(),
                                            torch.arange(first, frontier, dtype=torch.float32)), (first, frontier))
                found = d.positions_of(torch, r, torch.tensor([first]), last, 2 * r + 1)[0]
                inside = found >= 0
                self.assertEqual(int(inside.sum()), frontier - first)
                self.assertTrue(torch.equal(cache.v[1][1, 0, inside, 0].float(), found[inside].float()))
        frontier = 30
        window_reads_back(frontier)
        for count in (3, 1, 4, 2):   # rounds: their committed columns' feature rows are their positions
            cache.features[1, :, 0] = torch.arange(frontier, frontier + 4, dtype=torch.bfloat16)
            frontier += count
            view = SimpleNamespace(rows=2, frontier=torch.tensor([0, frontier]), catch_up_count=torch.tensor([0, count]))
            cache.catch_up(view)
            window_reads_back(frontier)
        positions = torch.arange(frontier, dtype=torch.float32)
        self.assertTrue(torch.equal(cache.v[0][1, 0, :frontier, 0].float(), positions))     # a full layer's
        self.assertTrue(torch.equal(cache.k[0][1, 0, :frontier, 0].float(), positions))
        self.assertEqual(d.ring(8, 4, 100), 12)
        self.assertEqual(d.ring(80, 4, 100), 0)   # a doubled ring past the context keeps every position

    def test_a_chunks_columns_as_slices_are_each_positions_spots(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        d = template("draft_cache")
        tokens, r = 40, 9
        for ring in (0, r):
            for first in (0, 5, 9, 13, 31):   # tokens - 1 among the last ones: the column no read reaches
                for count in range(1, tokens - first + 1):
                    want = torch.full((d.columns(ring, tokens),), -1)
                    row = max(0, count - ring) if ring else 0   # a ring's last positions
                    positions = torch.arange(first + row, first + count)
                    for at in d.spots(torch, ring, tokens, positions):
                        want[at] = positions - first
                    found = torch.full_like(want, -1)
                    for at, taken in d.runs(ring, tokens, first, count):
                        self.assertTrue(bool((found[at] == -1).all()), (ring, first, count))   # a column once
                        found[at] = torch.arange(count)[taken]
                    self.assertTrue(torch.equal(found, want), (ring, first, count))

    def test_a_padded_chunks_rows_are_kept_as_its_own_rows_are(self):
        # A captured prompt chunk computes the rows of its whole bucket inside its graph: keep() places the real ones.
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        from types import SimpleNamespace
        d = template("draft_cache")

        class Cache(d.FeatureCache):
            def cache_rows(self, taps, positions, prompt=False, tokens=None):
                k = (taps[:, :2] * 3 + positions[:, None]).to(torch.bfloat16)[:, None, :].expand(-1, 2, 2)
                return [(k, k + 1), (k + 2, k + 3), (k + 4, k + 5)]

        tokens, bucket = 64, 16
        cache = Cache(torch, torch.device("cpu"), 2, 4, 3, 2, 2, [0, 9, 5], tokens)
        prompt = list(range(45))
        hidden = torch.randn(len(prompt) + bucket, 3, generator=torch.Generator().manual_seed(5))
        eager, kept = SimpleNamespace(prompt=prompt), SimpleNamespace(prompt=prompt)
        for first in range(0, len(prompt) - 1, 11):
            count = min(11, len(prompt) - 1 - first)
            cache.prompt([(eager, first, count, first)], hidden)
            padded = torch.arange(first, first + bucket)   # the bucket's positions, its rows past `count` padding
            cache.keep(kept, first, count, cache.cache_rows(hidden[first:first + bucket], padded, prompt=True))
        for want, found in zip(eager.draft_rows, kept.draft_rows):
            for i in range(3):
                self.assertTrue(torch.equal(found[i], want[i]), i)
        self.assertTrue(bool(eager.draft_rows[0][0][:, :44].float().abs().sum() > 0))

    def test_a_writes_columns_are_spots_as_one_index_and_put_writes_them_at_once(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        d = template("draft_cache")
        tokens, r = 64, 9
        positions = torch.tensor([0, 8, 9, 17, 40, tokens - 1, 62])   # tokens - 1: an unused column's position
        self.assertTrue(torch.equal(d.columns_at(torch, 0, tokens, positions), positions))
        self.assertTrue(torch.equal(d.columns_at(torch, r, tokens, positions),
                                    torch.stack(d.spots(torch, r, tokens, positions))))
        cache = d.FeatureCache(torch, torch.device("cpu"), 3, 4, 3, 2, 4, [0, r], tokens)
        slots = torch.tensor([0, 2, 1, 1, 2, 0, 0])
        g = torch.Generator().manual_seed(3)
        k, v = (torch.randn(7, 2, 4, generator=g).to(torch.bfloat16) for _ in range(2))
        for i, ring in enumerate((0, r)):
            want_k, want_v = cache.k[i].clone(), cache.v[i].clone()
            for columns in d.spots(torch, ring, tokens, positions):
                want_k[slots, :, columns], want_v[slots, :, columns] = k, v
            cache.put(i, slots, positions, k, v)
            self.assertTrue(torch.equal(cache.k[i], want_k) and torch.equal(cache.v[i], want_v), ring)


class SpanTests(PluginTestCase):
    def test_the_calibration_fits_a_steps_seconds_and_a_rows_bytes(self):
        # The fit is Core's prompt-step budget's first guess (crit_plugins.steps, tests/test_steps.py).
        from crit_plugins.steps import fit
        costs = fit({(16, 0): 0.001, (64, 0): 0.002, (64, 1000): 0.003}, {16: 16 << 20, 64: 64 << 20})
        self.assertEqual(costs["m"], float(f"{1 << 20:.4g}"))
        self.assertEqual(set(costs), {"c", "a", "b", "m"})

class SpanKeyTests(PluginTestCase):
    def test_the_spans_calibration_is_keyed_by_the_options_the_configuration_sets(self):
        # The spans' timings and per-row bytes (Core's step arena) follow the plugins' options (exact_rows, a prefill
        # arithmetic): a record measured under another candidate's options does not answer for this one.
        from types import SimpleNamespace
        model = template("model")
        # (plugins named apart from the library's: the test reads the configuration, no plugin)
        use = {"model": "model-template", "recurrence": "a-recurrence", "experts": None}
        configuration = {"plugins": {"use": use, "options": {"a-recurrence": {"exact_rows": 4096},
                                                             "unused-experts": {"tile": 64},
                                                             "model-template": {}}}}
        parts = SimpleNamespace(context=SimpleNamespace(configuration=configuration), slots=lambda: list(use),
                                plugin=use.get)
        self.assertEqual(model.configured_options(parts), {"a-recurrence": {"exact_rows": 4096}})
        self.assertEqual(model.configured_options(SimpleNamespace(context=None, slots=list, plugin=use.get)), {})


class PassTests(PluginTestCase):
    """The order several requests' passes run in (passes.py): together through the layers. That they change no token is
    the engines' to show (crit_models.testing's test_prompts_run_layer_by_layer_...)."""

    class Made:
        """A pass of `chunks` chunks that stands at `layer` of 10, and logs what it runs."""

        def __init__(self, log, name, chunks=1, layer=0):
            self.log, self.name, self.chunks, self.layer, self.at = log, name, chunks, layer, 0
            self.m = SimpleNamespace(decoder=[None] * 10)
            self.steps, self.unit_seconds, self.step_seconds = 0, 0.0, 0.0

        @property
        def done(self):
            return self.layer >= 10

        def unit(self, timed):
            self.log.append((self.name, self.layer))
            self.at += 1
            if self.at == self.chunks:
                self.layer, self.at = self.layer + 1, 0

    def ran(self, **passes):
        log = []
        made = [self.Made(log, name, **where) for name, where in passes.items()]
        template("passes").run(made, None)
        self.assertTrue(all(one.done and one.steps == 1 for one in made))
        return log

    def test_passes_run_each_layer_one_after_another(self):
        log = self.ran(a={}, b={"chunks": 2}, c={})
        self.assertEqual([layer for _, layer in log], sorted(layer for _, layer in log))
        self.assertEqual(sorted(name for name, layer in log if layer == 4), ["a", "b", "b", "c"])

    def test_a_pass_that_starts_late_catches_up_where_that_shares_more_layers_than_the_wait(self):
        log = self.ran(ahead={"layer": 4}, late={})
        self.assertEqual(log[:4], [("late", layer) for layer in range(4)])
        self.assertEqual([layer for _, layer in log[4:]], [layer for layer in range(4, 10) for _ in "ab"])

    def test_a_pass_nearly_done_ends_first(self):
        log = self.ran(ahead={"layer": 6}, late={}, later={})
        self.assertEqual(log[:4], [("ahead", layer) for layer in range(6, 10)])
        self.assertEqual([layer for _, layer in log[4:]], [layer for layer in range(10) for _ in "ab"])

    def test_a_step_ends_at_its_deadline_and_runs_one_chunk_at_least(self):
        log = []
        made = [self.Made(log, "a"), self.Made(log, "b")]
        template("passes").run(made, 0.0)
        self.assertEqual((len(log), sum(one.steps for one in made)), (1, 1))


class PromptTierTests(PluginTestCase):
    def composed(self, pools, device="cuda"):
        import torch
        from types import SimpleNamespace
        model = template("model")
        spans = SimpleNamespace(prefill_seconds=lambda start, stop: (stop - start) * 1e-3)
        found = SimpleNamespace(pools=pools, kv_keys=list(pools), tiers_reason=None, spans=spans,
                                device=torch.device(device))
        return model, found

    def test_the_options_turn_the_host_and_disk_tiers_on_keyed_by_the_engine_fingerprint(self):
        import tempfile
        from types import SimpleNamespace
        from crit_plugins.prompt_tiers import PromptTiers
        model, found = self.composed({"kv": SimpleNamespace(sliding=0)})
        context = SimpleNamespace(fingerprint=lambda: "engine:1")
        tiers = model.ComposedModel._tiers
        self.assertIsNone(tiers(found, context, {"prompt_cache_host_share": 0.0, "prompt_cache_disk": ""}))
        made = tiers(found, context, {"prompt_cache_host_share": 0.25, "prompt_cache_disk": ""})
        self.assertIsInstance(made, PromptTiers)
        self.assertEqual((made.fingerprint, made.disk), ("engine:1", None))
        self.assertEqual(made.prefill(0, 1000), 1.0, "a restore is weighed against the prefill the spans predict")
        with tempfile.TemporaryDirectory() as root:
            made = tiers(found, context, {"prompt_cache_host_share": 0.0, "prompt_cache_disk": root,
                                          "prompt_cache_disk_gib": 2.0})
            self.assertEqual((type(made.disk).__name__, str(made.disk.root), made.disk.max_bytes),
                             ("RawStore", root, 2 << 30))
            made = tiers(found, context, {"prompt_cache_host_share": 0.0, "prompt_cache_disk": root})
            self.assertGreater(made.disk.max_bytes, 0, "without a budget, half the folder's free space")
        self.assertIsNone(found.tiers_reason)
        # Off with the reason: a sliding window's ring, or no fingerprint to key copies by.
        model, ring = self.composed({"local": SimpleNamespace(sliding=128)})
        self.assertIsNone(tiers(ring, context, {"prompt_cache_host_share": 0.25, "prompt_cache_disk": ""}))
        self.assertIn("ring", ring.tiers_reason)
        model, bare = self.composed({"kv": SimpleNamespace(sliding=0)})
        self.assertIsNone(tiers(bare, SimpleNamespace(), {"prompt_cache_host_share": 0.25, "prompt_cache_disk": ""}))
        self.assertIn("fingerprint", bare.tiers_reason)

    def test_the_host_tier_is_on_by_default_at_a_tenth_and_the_disk_tier_off(self):
        options = json.loads((HERE / "plugin.json").read_text(encoding="utf-8"))["options"]
        self.assertEqual((options["prompt_cache_host_share"]["default"], options["prompt_cache_disk"]["default"],
                          options["prompt_cache_disk_gib"]["default"]), (0.1, "", 0.0))
        from types import SimpleNamespace
        from crit_plugins.prompt_tiers import PromptTiers
        model, found = self.composed({"kv": SimpleNamespace(sliding=0)})
        made = model.ComposedModel._tiers(found, SimpleNamespace(fingerprint=lambda: "engine:1"),
                                          dict(template("compose").DEFAULTS))
        self.assertIsInstance(made, PromptTiers, "the default options make a host tier")
        self.assertIsNone(made.disk)

    def test_off_a_cuda_device_only_a_disk_tier_asked_runs(self):
        import tempfile
        from types import SimpleNamespace
        model, found = self.composed({"kv": SimpleNamespace(sliding=0)}, device="cpu")
        context = SimpleNamespace(fingerprint=lambda: "engine:1")
        tiers = model.ComposedModel._tiers
        self.assertIsNone(tiers(found, context, {"prompt_cache_host_share": 0.1, "prompt_cache_disk": ""}))
        self.assertIn("CUDA", found.tiers_reason)
        model, found = self.composed({"kv": SimpleNamespace(sliding=0)}, device="cpu")
        with tempfile.TemporaryDirectory() as root:
            made = tiers(found, context, {"prompt_cache_host_share": 0.1, "prompt_cache_disk": root,
                                          "prompt_cache_disk_gib": 1.0})
            self.assertEqual((made.host_bytes, type(made.disk).__name__), (0, "RawStore"))
        self.assertIsNone(found.tiers_reason)


class CheckpointTests(PluginTestCase):
    def test_the_index_names_the_shards_wherever_the_checkpoint_keeps_them(self):
        # The tensors are those of Core's description: a checkpoint may keep its shards in a subfolder, which only its
        # index names; a file beside the index that the index does not list (a draft layer stored apart) joins it, and a
        # tensor two files hold is refused.
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tensors").mkdir()
            shards = {"tensors/model-00001-of-00002.safetensors": {"a.weight": torch.ones(2, 3)},
                      "tensors/model-00002-of-00002.safetensors": {"b.weight": torch.full((4,), 2.0)}}
            for name, tensors in shards.items():
                save_file(tensors, str(root / name))
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 40},
                "weight_map": {tensor: name for name, tensors in shards.items() for tensor in tensors}}),
                encoding="utf-8")
            save_file({"mtp.weight": torch.zeros(5)}, str(root / "mtp.safetensors"))
            ck = checkpoint.Checkpoint(root)
            self.assertEqual(sorted(ck.names()), ["a.weight", "b.weight", "mtp.weight"])
            self.assertEqual((ck.shape("a.weight"), float(ck.get("b.weight", "cpu").sum()), ck.nbytes("mtp.weight")),
                             ((2, 3), 8.0, 20))
            ck.close()
            save_file({"a.weight": torch.zeros(1)}, str(root / "again.safetensors"))
            with self.assertRaisesRegex(ValueError, "'a.weight' is in model-00001-of-00002.safetensors and in again"):
                checkpoint.Checkpoint(root)

    def test_tensors_the_loads_reader_takes_are_the_mappings_tensors(self):
        # An engine's checkpoint takes its tensors from the load's reader (LoadContext.reads), a planner's from the
        # files' mappings: the same dtype, shape and bits, read ahead or as they are asked for. A copy is the caller's
        # own; a large tensor in host memory stays its file's mapping.
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import gc
        import tempfile
        from unittest import mock
        from crit_plugins.load_reads import LoadReads
        checkpoint = template("checkpoint")
        g = torch.Generator().manual_seed(7)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = {"a.weight": torch.randint(0, 255, (33, 77), generator=g, dtype=torch.uint8),
                     "a.scale": torch.randn(33, 5, generator=g).to(torch.bfloat16),
                     "b.weight": torch.randn(4097, generator=g).to(torch.float8_e4m3fn),
                     "c.global": torch.tensor(0.25), "d.weight": torch.randn(9000, generator=g)}
            second = {"e.words": torch.randint(-9, 9, (3, 1), generator=g, dtype=torch.int32),
                      "f.weight": torch.randn(7, 3, generator=g, dtype=torch.float64), "none": torch.empty(0, 3)}
            save_file(first, str(root / "model-00001-of-00002.safetensors"))
            save_file(second, str(root / "model-00002-of-00002.safetensors"))
            mapped = checkpoint.Checkpoint(root, [["^c[.]", "renamed."]])
            names = sorted(mapped.names())
            bits = lambda tensor: tensor.reshape(-1).view(torch.uint8).tolist()  # noqa: E731
            for ahead in (False, True):
                reads = LoadReads("cpu")
                ck = checkpoint.Checkpoint(root, [["^c[.]", "renamed."]], reads)
                if ahead:
                    reads.expect(ck.spans(names))
                with mock.patch.object(checkpoint, "HOST", 9000):
                    for name in names:
                        want, found = mapped.get(name, "cpu"), ck.get(name, "cpu")
                        self.assertEqual((found.dtype, tuple(found.shape), bits(found)),
                                         (want.dtype, tuple(want.shape), bits(want)), name)
                    self.assertEqual(list(ck.files), [str(root / "model-00001-of-00002.safetensors")], "d.weight alone")
                    ck.get("a.weight", "cpu").fill_(0)
                    self.assertEqual(bits(ck.get("a.weight", "cpu")), bits(mapped.get("a.weight", "cpu")))
                self.assertEqual(reads.counts["taken"], len(names) - 2 + 2)   # neither d.weight nor the empty one
                reads.finish()
                ck.close()
            mapped.close()
            del want, found
            gc.collect()   # the mappings end with their last tensor

    def test_held_tensors_are_the_mappings_tensors_read_past_the_page_cache(self):
        # A layer's experts are held before they are read one by one (hold): direct reads at a queue depth into
        # memory of the checkpoint's own. Every held tensor is the one the shard's mapping gives, in dtype, shape
        # and bits, across shards, a first tensor of a file and a last one that ends inside a block.
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        g = torch.Generator().manual_seed(5)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = {"layers.0.experts.0.weight": torch.randint(0, 255, (33, 77), generator=g, dtype=torch.uint8),
                     "layers.0.experts.0.scale": torch.randn(33, 5, generator=g).to(torch.bfloat16),
                     "layers.0.experts.1.weight": torch.randn(4097, generator=g).to(torch.float8_e4m3fn),
                     "layers.0.experts.1.global": torch.tensor(0.25),
                     "layers.0.other.weight": torch.randn(9000, generator=g)}
            second = {"layers.0.experts.2.words": torch.randint(-9, 9, (3, 1), generator=g, dtype=torch.int32),
                      "layers.1.experts.0.weight": torch.randn(7, 3, generator=g, dtype=torch.float64)}
            save_file(first, str(root / "model-00001-of-00002.safetensors"))
            save_file(second, str(root / "model-00002-of-00002.safetensors"))
            ck = checkpoint.Checkpoint(root)
            mapped = {name: ck.get(name, "cpu") for name in ck.names()}
            held = [name for name in ck.names() if name.startswith("layers.0.experts.")]
            for _ in range(2):   # a second hold reuses the memory of the first
                self.assertEqual(ck.hold("layers.0.experts."), sum(ck.nbytes(name) for name in held))
                self.assertEqual(sorted(ck._held), sorted(held))
                for name, want in mapped.items():
                    found = ck.get(name, "cpu")   # held or not, the same tensor
                    self.assertEqual((found.dtype, tuple(found.shape)), (want.dtype, tuple(want.shape)), name)
                    self.assertEqual(found.contiguous().view(-1).view(torch.uint8).tolist()
                                     if found.dim() else found.item(),
                                     want.contiguous().view(-1).view(torch.uint8).tolist() if want.dim() else want.item(),
                                     name)
                ck.release()
                self.assertEqual(ck._held, {})
            # lent (hold(lend=True)): the held memory itself where the tensor's offset keeps its element alignment, the
            # same tensor; a copy otherwise and without lend
            for lend in (False, True):
                ck.hold("layers.0.experts.", lend=lend)
                for name in held:
                    found, at = ck.get(name, "cpu"), ck._held[name]
                    self.assertTrue(torch.equal(found.contiguous().view(-1).view(torch.uint8),
                                                mapped[name].contiguous().view(-1).view(torch.uint8)), name)
                    before = found.contiguous().view(-1).view(torch.uint8)[0].item()
                    ck._buffer[at] ^= 0xFF
                    after = found.contiguous().view(-1).view(torch.uint8)[0].item()
                    ck._buffer[at] ^= 0xFF
                    self.assertEqual(after != before, lend and at % found.element_size() == 0, (name, lend))
                ck.release()
            self.assertEqual(ck.hold("layers.9."), 0)   # nothing of that name: the mappings serve
            # hold_next reads a prefix ahead on a thread: the hold of the same prefix takes it, another reads its own
            for ahead, then in (("layers.1.experts.", "layers.1.experts."), ("layers.1.experts.", "layers.0.experts."),
                                ("layers.0.experts.", "layers.0.experts.")):
                ck.hold("layers.0.experts.")
                ck.hold_next(ahead)
                want_held = [name for name in ck.names() if name.startswith(then)]
                self.assertEqual(ck.hold(then), sum(ck.nbytes(name) for name in want_held), (ahead, then))
                self.assertEqual(sorted(ck._held), sorted(want_held))
                for name in want_held:
                    self.assertTrue(torch.equal(ck.get(name, "cpu").contiguous().view(-1).view(torch.uint8),
                                                mapped[name].contiguous().view(-1).view(torch.uint8)), name)
                ck.release()
            ck.hold_next("layers.1.experts.")   # left in flight: close waits for it
            ck.close()
            # Tensors read in place keep the files mapped, and Windows deletes no mapped file.
            del mapped, found, want
            import gc
            gc.collect()

    def test_matrices_are_read_as_stored_with_compressed_scales_decoded(self):
        # MXFP8 (FP8 codes with one exponent byte per 32 inputs of a row) goes to the projections slot as mxfp8, FP8
        # in other blocks is read and re-encoded for a drafter, and NVFP4 whose scales the checkpoint keeps CSF-compressed (a base byte
        # a row, 4-bit codes above it, exception words) comes with its E4M3 scale bytes again.
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        base = torch.arange(16, dtype=torch.uint8) + 0x30
        packed = torch.full((16, 1), 1 | (2 << 4), dtype=torch.uint8)       # two groups a row: codes 1 and 2
        fixed = torch.cat([base.view(1, 16), packed.view(1, 16)], dim=1)
        words = torch.tensor([(3 * 2 + 1) | (0x77 << 24)], dtype=torch.int32)   # row 3, group 1 is 0x77
        with tempfile.TemporaryDirectory() as folder:
            save_file({"mx.weight": torch.zeros(4, 64).to(torch.float8_e4m3fn),
                       "mx.weight_scale": torch.full((4, 2), 127, dtype=torch.uint8),
                       "wide.weight": torch.zeros(256, 256).to(torch.float8_e4m3fn),
                       "wide.weight_scale": torch.ones(2, 2),
                       "csf.weight": torch.zeros(16, 16, dtype=torch.uint8),
                       "csf.weight_scale.nvfp4_csf_fixed": fixed,
                       "csf.weight_scale.nvfp4_csf_exceptions": words,
                       "csf.weight_scale_2": torch.tensor(0.5),
                       "emb.weight": torch.zeros(4, 16, dtype=torch.uint8),
                       "emb.weight_scale": torch.ones(4, 2).to(torch.float8_e4m3fn),
                       "emb.weight_scale_2": torch.tensor(0.25)}, str(Path(folder) / "model.safetensors"))
            ck = checkpoint.Checkpoint(Path(folder))
            matrices = checkpoint.Matrices(ck, None, {}, "cpu")
            self.assertEqual([matrices.format(name) for name in ("mx", "wide", "csf")],
                             ["mxfp8", "fp8:block", "nvfp4"])
            kind, stored = matrices.stored("mx")
            self.assertEqual((kind, tuple(stored["weight"].shape), tuple(stored["scale"].shape)),
                             ("mxfp8", (4, 64), (4, 2)))
            kind, stacked = matrices.stacked(["mx", "mx"])
            self.assertEqual((kind, tuple(stacked["scale"].shape)), ("mxfp8", (8, 2)))
            # FP8 in 128 x 128 blocks: read with its multipliers and handed to the projections slot as stored (it
            # loads fp8:block on fp8-block-rows), refused by name by a slot whose formats leave it out, re-encoded
            # where only a drafter reads it
            kind, stored = matrices.stored("wide")
            self.assertEqual((kind, stored["block"], tuple(stored["scale"].shape)), ("fp8:block", (128, 128), (2, 2)))

            class Slot:
                formats = ("bf16", "fp8:channel", "fp8:block")

                def load(self, tensors, fmt, role=None, encode=None):
                    return fmt, tensors
            matrices.proj = Slot()
            fmt, tensors = matrices.load(["wide"], "draft")
            self.assertEqual((fmt, tensors["block"]), ("fp8:block", (128, 128)))
            class Narrow(Slot):
                formats = ("bf16", "fp8:channel")
            matrices.proj = Narrow()
            with self.assertRaisesRegex(ValueError, "FP8 in blocks of"):
                matrices.load(["wide"], "draft")
            matrices.proj = None
            kind, encoded = matrices.reformat("wide", "nvfp4")
            self.assertEqual((kind, tuple(encoded["weight"].shape), tuple(encoded["scale"].shape)),
                             ("nvfp4", (256, 128), (256, 16)))
            self.assertEqual(matrices.reformat("wide", "bf16")[1]["weight"].dtype, torch.bfloat16)
            kind, stored = matrices.stored("csf")
            scales = stored["scale"].view(torch.uint8)
            want = torch.stack([base + 1, base + 2], dim=1)
            want[3, 1] = 0x77
            self.assertEqual((kind, stored["scale"].dtype), ("nvfp4", torch.float8_e4m3fn))
            self.assertTrue(torch.equal(scales, want))
            self.assertEqual(float(stored["global_scale"]), 2.0)   # ModelOpt's multiplier, as crit's divisor
            # An NVFP4 table (a W4A16 group's embedding) as the embeddings slot reads it: its scales as stored and
            # the global multiplier; none for compressed scales or another format
            self.assertEqual(matrices.nvfp4_table("emb"), ("emb.weight_scale", 0.25))
            self.assertEqual((matrices.nvfp4_table("csf"), matrices.nvfp4_table("mx")), (None, None))
            ck.close()
            # Tensors read in place keep the file mapped, and Windows deletes no mapped file.
            del matrices, stored, stacked, encoded, scales, tensors
            import gc
            gc.collect()

    def test_fp8_matrices_each_with_its_own_tensor_scale_stack_as_rows_with_that_scale(self):
        # ModelOpt stores one scale per FP8 matrix, and two matrices of one input (a gated delta layer's qkv and z)
        # may differ: stacked, the codes stay as stored and every row keeps its own matrix's scale (fp8:channel).
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        a, b = torch.randn(3, 32).to(torch.float8_e4m3fn), torch.randn(2, 32).to(torch.float8_e4m3fn)
        with tempfile.TemporaryDirectory() as folder:
            save_file({"a.weight": a, "a.weight_scale": torch.tensor(0.5), "b.weight": b,
                       "b.weight_scale": torch.tensor(0.25), "c.weight": b.clone(), "c.weight_scale": torch.tensor(0.5)},
                      str(Path(folder) / "model.safetensors"))
            ck = checkpoint.Checkpoint(Path(folder))
            matrices = checkpoint.Matrices(ck, None, {}, "cpu")
            self.assertEqual(matrices.format("a"), "fp8:tensor")
            kind, stacked = matrices.stacked(["a", "b"])
            self.assertEqual(kind, "fp8:channel")
            self.assertTrue(torch.equal(stacked["weight"].view(torch.uint8), torch.cat([a, b]).view(torch.uint8)))
            self.assertEqual(stacked["scale"].tolist(), [0.5, 0.5, 0.5, 0.25, 0.25])
            kind, same = matrices.stacked(["a", "c"])   # one scale for both: still one for the stack
            self.assertEqual((kind, same["scale"].dim(), float(same["scale"])), ("fp8:tensor", 0, 0.5))
            ck.close()
            del matrices, stacked, same
            import gc
            gc.collect()

    def test_expert_stacks_under_a_layouts_names_read_as_stored(self):
        # A checkpoint that names its tensors its own way (the layout's `names`) and stores its experts as two stacks:
        # NVFP4 whose factor is an amax over a denominator, one amax an expert, with each gate row beside its up row;
        # and MXFP8. Each expert reaches the slot as stored, gate rows then up rows, and decodes to the values the
        # checkpoint's reference decodes it to (E2M1 codes x E4M3 scale x amax / denominator, rows de-interleaved).
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        g = torch.Generator().manual_seed(7)
        experts, inter, hidden = 3, 16, 64
        codes = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), dtype=torch.uint8, generator=g)
        scale = (torch.rand(experts, 2 * inter, hidden // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)
        amax = torch.rand(experts, generator=g) + 0.5
        denominator = torch.tensor([3.0])
        down_codes = torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8, generator=g)
        down_scale = torch.ones(experts, hidden, 1).to(torch.float8_e4m3fn)
        mx = (torch.randn(experts, 2 * inter, hidden, generator=g)).to(torch.float8_e4m3fn)
        mx_scale = torch.randint(120, 130, (experts, 2 * inter, hidden // 32), dtype=torch.uint8, generator=g)
        names = [[r"experts\.w13_", "experts.gate_up_proj."], [r"experts\.w2_", "experts.down_proj."]]
        e2m1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))

        def reference(weight, block_scale, factor):   # the reference's decode, then its Interleave(dim=1)
            pairs = torch.stack((e2m1[weight.long() & 0xF], e2m1[weight.long() >> 4]), dim=-1)
            values = pairs.view(*block_scale.shape, 16) * block_scale.float()[..., None] * factor
            values = values.reshape(weight.shape[0], -1)
            return values.reshape(values.shape[0] // 2, 2, -1).transpose(0, 1).reshape(values.shape)

        with tempfile.TemporaryDirectory() as folder:
            save_file({"l0.experts.w13_weight": codes, "l0.experts.w13_weight_scale": scale,
                       "l0.experts.w13_weight_amax": amax, "l0.experts.w13_weight_outer_scale_denominator": denominator,
                       "l0.experts.w2_weight": down_codes, "l0.experts.w2_weight_scale": down_scale,
                       "l0.experts.w2_weight_amax": amax.clone(),
                       "l0.experts.w2_weight_outer_scale_denominator": denominator.clone(),
                       "l1.experts.w13_weight": mx, "l1.experts.w13_weight_scale": mx_scale,
                       "l1.experts.w2_weight": torch.zeros(experts, hidden, inter * 8).to(torch.float8_e4m3fn),
                       "l1.experts.w2_weight_scale": torch.full((experts, hidden, inter * 8 // 32), 127,
                                                                dtype=torch.uint8)},
                      str(Path(folder) / "model.safetensors"))
            ck = checkpoint.Checkpoint(Path(folder), names)
            self.assertIn("l0.experts.gate_up_proj.weight_amax", ck)
            self.assertEqual(ck.stored_names["l0.experts.gate_up_proj.weight"], "l0.experts.w13_weight")
            matrices = checkpoint.Matrices(ck, None, {}, "cpu")
            self.assertEqual([matrices.format(f"l{i}.experts.gate_up_proj") for i in (0, 1)], ["nvfp4", "mxfp8"])
            # what the model begins the experts slot with: each layer's own format, one the target is re-encoded to in all
            # but the stacks that keep their scales, and a draft layer's 16-bit ones re-encoded to the first layer's
            model = template("model").ComposedModel
            held = SimpleNamespace(ck=ck, matrices=matrices, layers=2, experts_at="experts.", experts_encode=None,
                                   expert_format="nvfp4", layer_prefix=lambda i: f"l{i}.",
                                   EXPERT_ENCODINGS=model.EXPERT_ENCODINGS)
            for name in ("_stored_format", "expert_want"):
                setattr(held, name, functools.partial(getattr(model, name), held))
            self.assertEqual([model._held_format(held, i) for i in (0, 1)], ["nvfp4", "mxfp8"])
            held.experts_encode = "nvfp4"
            self.assertEqual([model._held_format(held, i) for i in (0, 1)], ["nvfp4", "mxfp8"])
            for e in range(experts):
                fmt, gate_up, down = matrices.stacked_expert("l0.experts.gate_up_proj", "l0.experts.down_proj", e,
                                                             interleaved=True)
                self.assertEqual((fmt, tuple(gate_up["weight"].shape)), ("nvfp4", (2 * inter, hidden // 2)))
                self.assertAlmostEqual(float(gate_up["global_scale"]), float(denominator / amax[e]), places=6)
                # crit's convention: code x scale / global_scale (a divisor), the rows as they reach the slot
                w, sc = gate_up["weight"].long(), gate_up["scale"].float()
                pairs = torch.stack((e2m1[w & 0xF], e2m1[w >> 4]), dim=-1).view(*sc.shape, 16)
                decoded = (pairs * sc[..., None] / gate_up["global_scale"]).reshape(2 * inter, hidden)
                want = reference(codes[e], scale[e], float(amax[e] / denominator))
                self.assertTrue(torch.allclose(decoded, want, rtol=1e-6, atol=1e-6), e)
                fmt, gate_up, down = matrices.stacked_expert("l1.experts.gate_up_proj", "l1.experts.down_proj", e,
                                                          interleaved=True)
                self.assertEqual(fmt, "mxfp8")
                self.assertTrue(torch.equal(gate_up["weight"].view(torch.uint8),
                                            torch.cat([mx[e, 0::2], mx[e, 1::2]]).view(torch.uint8)))
                self.assertTrue(torch.equal(gate_up["scale"], torch.cat([mx_scale[e, 0::2], mx_scale[e, 1::2]])))
            ck.close()
            del held, matrices, gate_up, down
            import gc
            gc.collect()

    def test_an_experts_gate_and_up_are_handed_apart_as_expert_stacks_them(self):
        # expert_parts: an expert's matrices as stored, gate and up apart (an experts plugin's load_layer stacks them
        # as it packs them), the tensors expert() stacks by rows; gate and up stored in two formats are refused.
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        g = torch.Generator().manual_seed(3)
        inter, hidden, tensors = 16, 64, {}
        for name, rows, cols in (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)):
            at = f"q.experts.0.{name}."
            tensors[at + "weight"] = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
            tensors[at + "weight_scale"] = (torch.rand(rows, cols // 16, generator=g) + 0.5).to(torch.float8_e4m3fn)
            tensors[at + "weight_scale_2"] = torch.rand((), generator=g) + 0.5
            tensors[at + "input_scale"] = torch.tensor(2.0)
            tensors[f"b.experts.0.{name}.weight"] = torch.randn(rows, cols, generator=g).bfloat16()
        tensors["m.experts.0.gate_proj.weight"] = tensors["b.experts.0.gate_proj.weight"]
        for key in ("weight", "weight_scale", "weight_scale_2"):
            tensors[f"m.experts.0.up_proj.{key}"] = tensors[f"q.experts.0.up_proj.{key}"]
        tensors["m.experts.0.down_proj.weight"] = tensors["b.experts.0.down_proj.weight"]
        with tempfile.TemporaryDirectory() as folder:
            save_file({name: value.clone() for name, value in tensors.items()}, str(Path(folder) / "model.safetensors"))
            ck = checkpoint.Checkpoint(Path(folder))
            matrices = checkpoint.Matrices(ck, None, {}, "cpu")
            names = [f"q.experts.0.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
            fmt, gate_up, down = matrices.expert(*names)
            kind, (gate, up), down_part = matrices.expert_parts(*names, "cpu")
            self.assertEqual((kind, fmt), ("nvfp4", "nvfp4"))
            for key in ("weight", "scale"):
                self.assertTrue(torch.equal(torch.cat([gate[key], up[key]]).view(torch.uint8),
                                            gate_up[key].view(torch.uint8)), key)
            self.assertTrue(torch.equal(torch.cat([part["global_scale"].expand(inter) for part in (gate, up)]),
                                        gate_up["global_scale"]))
            self.assertEqual(float(gate["input_scale"]), float(gate_up["input_scale"]))
            self.assertTrue(all(torch.equal(down_part[key].view(torch.uint8) if key == "scale" else down_part[key],
                                            down[key].view(torch.uint8) if key == "scale" else down[key])
                                for key in down))
            names = [f"b.experts.0.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
            fmt, gate_up, down = matrices.expert(*names)
            kind, (gate, up), down_part = matrices.expert_parts(*names)
            self.assertEqual((kind, fmt), ("bf16", "bf16"))
            self.assertTrue(torch.equal(torch.cat([gate, up]), gate_up) and torch.equal(down_part, down))
            with self.assertRaisesRegex(ValueError, "different formats"):
                matrices.expert_parts(*[f"m.experts.0.{name}" for name in ("gate_proj", "up_proj", "down_proj")])
            ck.close()
            del matrices, gate_up, down, gate, up, down_part
            import gc
            gc.collect()

    def test_a_draft_layers_16_bit_stacks_re_encode_as_its_experts_stored_apart_do(self):
        # A draft layer whose experts a checkpoint stores as 16-bit stacks beside target experts in another format
        # (an NVFP4 checkpoint keeping its MTP layer's experts BF16): each expert of the stack reaches the slot in the
        # slot's format with the same bits as the same expert stored one matrix apart and re-encoded.
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch and safetensors")
        import tempfile
        checkpoint = template("checkpoint")
        g = torch.Generator().manual_seed(3)
        inter, hidden = 16, 64
        gate, up = (torch.randn(inter, hidden, generator=g).to(torch.bfloat16) for _ in range(2))
        down = torch.randn(hidden, inter, generator=g).to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as folder:
            save_file({"e.0.gate_proj.weight": gate, "e.0.up_proj.weight": up, "e.0.down_proj.weight": down},
                      str(Path(folder) / "model.safetensors"))
            ck = checkpoint.Checkpoint(Path(folder))
            matrices = checkpoint.Matrices(ck, None, {}, "cpu")
            for want in ("nvfp4", "fp8:channel"):
                fmt, gate_up, down_t = matrices.encoded_expert(torch.cat([gate, up]), down, want)
                apart = matrices.expert("e.0.gate_proj", "e.0.up_proj", "e.0.down_proj", want)
                self.assertEqual(fmt, apart[0], want)
                for got, expected in ((gate_up, apart[1]), (down_t, apart[2])):
                    self.assertEqual(set(got), set(expected), want)
                    for key, value in got.items():
                        if hasattr(value, "view"):
                            self.assertTrue(torch.equal(value.float(), expected[key].float()), (want, key))
            with self.assertRaisesRegex(ValueError, "re-encode to bf16, nvfp4 or fp8:channel"):
                matrices.encoded_expert(torch.cat([gate, up]), down, "mxfp8")
            ck.close()
            del matrices, gate_up, down_t, apart
            import gc
            gc.collect()


class HostTablesTests(unittest.TestCase):
    def test_the_tables_held_off_the_device_are_what_an_experts_tier_leaves_of_host_memory(self):
        # The lookup tables the load holds in host memory off the device take host memory after the experts plugin
        # chooses its tier: begin(host_bytes) is told their bytes. Tables read in place from their files take only
        # page cache the kernel can take back: they count nothing.
        from types import SimpleNamespace
        model = template("model")
        tensors = {"tables.ngram": 6 << 30, "tables.embed_tokens": 1 << 30, "head": 1 << 30}

        def found(place, off_device=(), offload=False, reads_files=False):
            plan = {name: ("host" if any(name.startswith(p) for p in off_device) else "device") for name in tensors}
            parts = {"embeddings": SimpleNamespace(place=place, reads_files=reads_files),
                     "placement": SimpleNamespace(prefixes=list(off_device), plan=lambda tensors, budget: dict(plan))}
            got = SimpleNamespace(parts=parts, offload=offload)
            got._tables_in_files = lambda: model.ComposedModel._tables_in_files(got)
            return got

        def held(*args, **kwargs):
            return model.ComposedModel._host_tables(found(*args, **kwargs), tensors)
        self.assertEqual(held("device", ["tables."]), 0)
        self.assertEqual(held("host"), 7 << 30)
        self.assertEqual(held("files"), 0)
        self.assertEqual(held("auto", ["experts.", "tables.ngram"]), 6 << 30)
        self.assertEqual(held("auto"), 0)   # no off_device: every table on the device
        # Experts off the device take the host memory: at auto, an embeddings plugin that reads tables from their
        # files reads them there, and they leave the experts' tier all of it. One that holds every table
        # (memory-table-rows) keeps them in host memory, counted.
        self.assertEqual(held("auto", ["tables."], offload=True, reads_files=True), 0)
        self.assertEqual(held("auto", ["tables."], offload=True), 7 << 30)
        self.assertEqual(held("auto", ["tables."], reads_files=True), 7 << 30)
        with mock.patch.object(model, "_host_available", return_value=64 << 30):
            placed = model.ComposedModel._place_groups(found("auto", ["tables."], offload=True, reads_files=True),
                                                       dict(tensors), 32 << 30)
            self.assertEqual(placed, {"tables.ngram": "files", "tables.embed_tokens": "files", "head": "device"})
            placed = model.ComposedModel._place_groups(found("auto", ["tables."], reads_files=True), dict(tensors),
                                                       32 << 30)
            self.assertEqual(placed["tables.ngram"], "host")


class DevicePlanTests(PluginTestCase):
    def test_the_plan_prices_each_matrix_at_the_bytes_the_projections_slot_holds_it_in(self):
        # Gemma 4's NVFP4 checkpoint keeps attention and the head in BF16, which quality mode speed holds in FP8: the
        # plan counted them at their stored bytes, and the tied head (a matrix of its own beside the embedding table,
        # which the plan may put off the device) not at all.
        from types import SimpleNamespace
        model = template("model")
        shapes = {"model.layers.0.self_attn.q_proj.weight": (64, 32), "model.layers.0.mlp.down_proj.weight": (32, 64),
                  "model.layers.0.mlp.experts.0.down_proj.weight": (32, 64), "model.embed_tokens.weight": (100, 32)}
        formats = {"model.layers.0.self_attn.q_proj": "bf16", "model.layers.0.mlp.down_proj": "nvfp4",
                   "model.layers.0.mlp.experts.0.down_proj": "bf16", "model.embed_tokens": "bf16"}
        asked = []

        def held(fmt, rows, columns, stored, role=None):   # a slot that holds 16-bit matrices in half their bytes
            asked.append((rows, columns, role))
            return stored // 2
        engine = object.__new__(model.ComposedModel)
        engine.ck = type("Ck", (), {"shape": lambda self, n: shapes[n], "names": lambda self: list(shapes),
                                    "nbytes": lambda self, n: 999, "__contains__": lambda self, n: n in shapes})()
        engine.matrices = SimpleNamespace(has=lambda b: b in formats, format=lambda b: formats[b])
        engine.parts, engine.mtp, engine.head_rows = {"projections": SimpleNamespace(held_bytes=held)}, False, 96
        tensors = {name: 999 for name in shapes if "embed" not in name}
        engine._held_bytes(tensors, "model.embed_tokens", True, ("model.layers.0.mlp.experts",))
        self.assertEqual(tensors, {"model.layers.0.self_attn.q_proj.weight": 64 * 32,   # 16-bit: held bytes
                                   "model.layers.0.mlp.down_proj.weight": 999,          # quantized: as stored
                                   "model.layers.0.mlp.experts.0.down_proj.weight": 999,   # the experts slot's
                                   "head": 96 * 32})                                    # the tied head's rows
        self.assertEqual(asked, [(64, 32, None), (96, 32, "head")])
        # A layer loop that names its matrices' roles has them priced so.
        asked.clear()
        engine.residual = SimpleNamespace(role=lambda base: "up" if base.endswith("q_proj") else None)
        engine._held_bytes({name: 999 for name in shapes if "embed" not in name}, "model.embed_tokens", True,
                           ("model.layers.0.mlp.experts",))
        self.assertEqual(asked, [(64, 32, "up"), (96, 32, "head")])
        # A slot without held_bytes holds every matrix as stored; the tied head is still a copy of its own.
        engine.parts = {"projections": SimpleNamespace()}
        tensors = {"model.layers.0.self_attn.q_proj.weight": 999}
        engine._held_bytes(tensors, "model.embed_tokens", True, ())
        self.assertEqual(tensors, {"model.layers.0.self_attn.q_proj.weight": 999, "head": 96 * 32 * 2})


class LogitTests(PluginTestCase):
    def test_capped_logits_keep_their_bits_in_one_fp32_copy(self):
        # A score's slice of a 262,144-token vocabulary held three FP32 copies of its logits with the cap (12 bytes a
        # logit, measured: 384 MiB at 128 rows), two without; the cap now takes no copy of its own.
        from types import SimpleNamespace
        import torch
        model = template("model")
        engine = object.__new__(model.ComposedModel)
        head = torch.randn(40, 8, generator=torch.Generator().manual_seed(1))
        engine.torch, engine.head, engine.vocabulary, engine.softcap = torch, head, 37, 30.0
        engine.rows = SimpleNamespace(rows=lambda n: None)
        engine.program = SimpleNamespace(matmul=lambda h, m, groups: (h @ m.T).to(torch.bfloat16))
        h = torch.randn(5, 8, generator=torch.Generator().manual_seed(2)) * 40
        want = (h @ head.T).to(torch.bfloat16).float()[..., :37]
        got = engine._logits_rows(h)
        self.assertTrue(torch.equal(got, torch.tanh(want / 30.0) * 30.0))
        self.assertEqual(got.dtype, torch.float32)

    def test_the_layouts_logit_multiplier_scales_the_logits_ahead_of_the_cap(self):
        # logit_multiplier: a family's fixed factor on its logits (a config key), applied before the tanh cap.
        from types import SimpleNamespace
        import torch
        model = template("model")
        engine = object.__new__(model.ComposedModel)
        head = torch.randn(40, 8, generator=torch.Generator().manual_seed(1))
        engine.torch, engine.head, engine.vocabulary, engine.softcap = torch, head, 37, 20.0
        engine.logit_multiplier = 0.25
        engine.rows = SimpleNamespace(rows=lambda n: None)
        engine.program = SimpleNamespace(matmul=lambda h, m, groups: (h @ m.T).to(torch.bfloat16))
        h = torch.randn(5, 8, generator=torch.Generator().manual_seed(2)) * 40
        want = (h @ head.T).to(torch.bfloat16).float()[..., :37] * 0.25
        self.assertTrue(torch.allclose(engine._logits_rows(h), torch.tanh(want / 20.0) * 20.0))

    def test_a_shortlist_scores_its_rows_alone_and_the_rest_at_minus_infinity(self):
        # head_vocab / draft_vocab: the head's rows of the shortlist's ids multiplied alone, scattered back to the
        # vocabulary (-inf off it); the cap first; a prompt's scores (full) and a draft without one keep the full head.
        from types import SimpleNamespace
        import torch
        model = template("model")
        shortlist = template("shortlist")
        engine = object.__new__(model.ComposedModel)
        head = torch.randn(40, 8, generator=torch.Generator().manual_seed(1))
        ids = [0, 3, 4, 36]
        engine.torch, engine.head, engine.draft_matrix, engine.vocabulary, engine.softcap = torch, head, head, 37, 30.0
        engine.rows = SimpleNamespace(rows=lambda n: None)
        engine.program = SimpleNamespace(matmul=lambda h, m, groups: (h @ m.T).to(torch.bfloat16))
        engine.head_shortlist = shortlist.Shortlist(torch, ids, head[ids], 37, "cpu")
        h = torch.randn(5, 8, generator=torch.Generator().manual_seed(2)) * 40
        full = torch.tanh((h @ head.T).to(torch.bfloat16).float()[..., :37] / 30.0) * 30.0
        got = engine._logits_rows(h)
        self.assertEqual(tuple(got.shape), (5, 37))
        self.assertTrue(torch.equal(got[:, ids], full[:, ids]))
        off = [i for i in range(37) if i not in ids]
        self.assertTrue(torch.isneginf(got[:, off]).all())
        self.assertTrue(torch.equal(engine._logits_rows(h, full=True), full))
        self.assertTrue(torch.equal(engine._logits_rows(h, draft=True), full))   # no draft shortlist
        engine.draft_shortlist = engine.head_shortlist
        self.assertTrue(torch.equal(engine.raw_logits(h)[:, ids], (h @ head[ids].T).to(torch.bfloat16).float()))

    def test_a_target_shortlist_is_relaxed_only_and_a_draft_shortlist_needs_a_draft_head(self):
        model = template("model")
        engine = object.__new__(model.ComposedModel)
        engine.mtp, engine.draft_block = False, None
        relaxed = {"decode": "repeatable", "prompt": "repeatable"}
        self.assertEqual(engine._shortlists_asked({"head_vocab": 0, "draft_vocab": 0}, None), {})
        self.assertEqual(engine._shortlists_asked({"head_vocab": 32768}, relaxed), {"head_vocab": 32768})
        for asked in (None, {"decode": "row-exact", "prompt": "exact"}, {"decode": "repeatable", "prompt": "exact"}):
            with self.assertRaisesRegex(ValueError, "relaxed"):
                engine._shortlists_asked({"head_vocab": 32768}, asked)
        with self.assertRaisesRegex(ValueError, "no MTP layer"):
            engine._shortlists_asked({"draft_vocab": 16384}, None)
        engine.mtp = True
        self.assertEqual(engine._shortlists_asked({"draft_vocab": 16384}, None), {"draft_vocab": 16384})

    def test_a_draft_shortlist_leaves_no_whole_draft_head_copy(self):
        # draft_head nvfp4 with draft_vocab: the drafts read the shortlist's rows alone, so no whole copy is made, and
        # a draft step's bytes count those rows of the head.
        from types import SimpleNamespace
        model = template("model")
        engine = object.__new__(model.ComposedModel)
        engine.mtp, engine.vocabulary, engine.shortlist_asked = True, 1000, {}
        engine.head_base, engine.draft_prefix, engine.config = "lm_head", "mtp.", SimpleNamespace(moe=None)
        engine._draft_experts = lambda: "mtp.experts."
        engine.ck = SimpleNamespace(names=lambda: ["mtp.a", "lm_head.weight"],
                                    nbytes={"mtp.a": 300, "lm_head.weight": 8000}.get)
        for stored, copied in (("BF16", 2000), ("F8_E4M3", 4000)):
            engine.ck.headers = {"lm_head.weight": SimpleNamespace(dtype=stored)}
            engine.options, engine.shortlist_asked = {"draft_head": "nvfp4"}, {}
            self.assertTrue(engine._copies_draft_head(engine.options))
            self.assertEqual(engine._draft_bytes(False, None), 300 + copied)
            engine.shortlist_asked = {"draft_vocab": 250}
            self.assertFalse(engine._copies_draft_head(engine.options))
            self.assertEqual(engine._draft_bytes(False, None), 300 + copied // 4)
        engine.shortlist_asked = {}
        self.assertFalse(engine._copies_draft_head({"draft_head": "shared"}))

    def test_shortlist_rows_keep_the_special_tokens_then_the_most_counted(self):
        import json
        import tempfile
        shortlist = template("shortlist")
        rows = shortlist.shortlist_rows(1000, 5, {7: 3, 9: 3, 2: 1, 500: 9}, required=(999,))
        self.assertEqual(len(rows), 128)                       # whole row tiles
        self.assertEqual(rows, sorted(rows))
        self.assertTrue({999, 500, 7, 9, 2} <= set(rows))
        self.assertEqual(rows[:4], [0, 1, 2, 3])              # the rest: the lowest ids
        self.assertEqual(shortlist.shortlist_rows(100, 5000), list(range(100)))
        ranked = shortlist.shortlist_rows(300, 128, {i: 300 - i for i in range(150, 300)})
        self.assertEqual(ranked, list(range(150, 278)))       # the most counted, ascending
        with self.assertRaises(ValueError):
            shortlist.shortlist_rows(1000, 128, required=range(200))
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/counts.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"counts": [0, 4, 0, 2, 9]}, f)
            self.assertEqual(shortlist.read_counts(path, 4), {1: 4, 3: 2})
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"7": 1, "2": 5}, f)
            self.assertEqual(shortlist.read_counts(path, 10), {7: 1, 2: 5})
            with open(f"{folder}/tokenizer.json", "w", encoding="utf-8") as f:
                json.dump({"added_tokens": [{"id": 5, "special": True}, {"id": 6, "special": False}]}, f)
            with open(f"{folder}/tokenizer_config.json", "w", encoding="utf-8") as f:
                json.dump({"added_tokens_decoder": {"11": {"special": True}, "12": {"special": False}}}, f)
            with open(f"{folder}/generation_config.json", "w", encoding="utf-8") as f:
                json.dump({"eos_token_id": [8, 9]}, f)
            from types import SimpleNamespace
            from crit_core.model import open_model
            whole = SimpleNamespace(config={"eos_token_id": 1}, json=open_model(folder).json)
            self.assertEqual(shortlist.special_ids(whole), {1, 5, 8, 9, 11})

    def test_a_scores_slice_of_logits_is_sized_by_its_bytes(self):
        # Two FP32 copies a logit at a slice's peak: 128 rows up to a 131,072-token vocabulary, 64 at 262,144.
        model = template("model")
        engine = object.__new__(model.ComposedModel)
        for vocabulary, rows in ((32000, 128), (131072, 128), (151936, 110), (262144, 64), (10 ** 9, 1)):
            engine.vocabulary = vocabulary
            self.assertEqual(engine.score_slice(), rows, vocabulary)
            self.assertLessEqual(rows * vocabulary * 8, max(model.SCORE_BYTES, vocabulary * 8))


class PromptCacheTrimTests(PluginTestCase):
    def test_kept_sequences_are_priced_against_a_full_pool_and_never_a_ring(self):
        # A model whose first KV pool is a sliding window's ring: an 8k kept prompt counted 512 pages against the
        # ring pool's 270 and was evicted as soon as it was kept (every follow-up prefilled whole).
        from types import SimpleNamespace
        model = template("model")
        engine = object.__new__(model.ComposedModel)
        evicted = []
        engine.cache = SimpleNamespace(kept={"a": SimpleNamespace(tokens=list(range(8192)))},
                                       evict=lambda: evicted.append(engine.cache.kept.popitem()))
        engine.reservations = SimpleNamespace(reserved=0)
        engine.pool = SimpleNamespace(page=16, pages=270, sliding=1024)
        engine._trim()
        self.assertEqual(evicted, [])                    # all pools rings: the pools evict when short (on_exhausted)
        engine.pool = SimpleNamespace(page=16, pages=270, sliding=0)
        engine._trim()
        self.assertEqual(len(evicted), 1)                # a full pool of 270 pages cannot hold its 512


class ExactnessTests(PluginTestCase):
    """The model states the level of its own blocks' arithmetic (exactness()), the lowest a block states, None where
    only element-wise glue is its own; and a strict engine (rows_alone) takes each block's strict path."""

    def test_the_model_states_the_lowest_level_its_blocks_state(self):
        from types import SimpleNamespace
        model = template("model").ComposedModel.__new__(template("model").ComposedModel)

        def block(decode, prompt):
            return SimpleNamespace(exactness=lambda: {"decode": decode, "prompt": prompt})
        glue = SimpleNamespace()   # a block without exactness(): element-wise glue, the slots' rows
        model.residual, model.images = glue, None
        model.decoder = [SimpleNamespace(mixer=glue, ffn=glue, before=[])]
        self.assertEqual(model.exactness(), {"decode": None, "prompt": None})
        model.images = block(None, "repeatable")   # the layout's images block states its prompt rows too
        self.assertEqual(model.exactness(), {"decode": None, "prompt": "repeatable"})
        model.images = None
        model.decoder = [SimpleNamespace(mixer=block("row-exact", "exact"), ffn=glue, before=[]),
                         SimpleNamespace(mixer=block("row-exact", "repeatable"), ffn=block(None, None),
                                         before=[block("declared", "declared")])]
        self.assertEqual(model.exactness(), {"decode": "row-exact", "prompt": "repeatable"})
        model.residual = block("repeatable", None)
        self.assertEqual(model.exactness(), {"decode": "repeatable", "prompt": "repeatable"})

    def test_every_library_block_states_its_levels_or_is_named_glue(self):
        # Each block, residual and seam of crit's library techniques, and the core's transformers fallback, either states its
        # levels (exactness()) or is named in blocks.GLUE, one or the other; drafters are exempt (their rows are drafts).
        from crit.models import mounted
        techniques = HERE.parents[1] / "techniques"
        if not techniques.is_dir():   # an engine's copy of the core: the library's techniques are not beside it
            self.skipTest("the library's techniques are not beside this core (models/techniques)")
        glue, seen = template("blocks").GLUE, set()
        for entry in sorted(techniques.glob("*/*/entry.json")):
            spec = json.loads(entry.read_text(encoding="utf-8"))
            module = mounted(spec["source"])
            for kind in ("blocks", "residuals", "seams"):
                for name in spec["provides"].get(kind, ()):
                    with self.subTest(technique=spec["id"], block=name):
                        states = callable(getattr(getattr(module, kind.upper())[name], "exactness", None))
                        self.assertNotEqual(states, name in glue,
                                            f"{name} {'states its levels and is' if states else 'neither states its levels nor is'} "
                                            f"named in blocks.GLUE")
                        seen.add(name)
        self.assertTrue(callable(template("fallback").TransformersBlock.exactness))
        self.assertEqual(glue - seen, set(), "blocks.GLUE names a block no library technique provides")

    def test_the_transformers_block_calls_its_module_a_row_at_a_time_where_the_engine_is_strict(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        from types import SimpleNamespace
        fallback = template("fallback")
        block = fallback.TransformersBlock.__new__(fallback.TransformersBlock)
        calls = []

        def module(rows):
            calls.append(rows.shape[1])
            return (rows * 2,)
        block.module, h, ctx = module, torch.randn(5, 4), SimpleNamespace(compute=lambda fn, *rows: fn(*rows))
        for rows_alone, levels, shapes in ((True, ("row-exact", "exact"), [1] * 5), (False, ("repeatable",) * 2, [5])):
            with self.subTest(rows_alone=rows_alone):
                calls.clear()
                block.m = SimpleNamespace(torch=torch, rows_alone=rows_alone)
                self.assertEqual(block.exactness(), dict(zip(("decode", "prompt"), levels)))
                self.assertTrue(torch.equal(block.forward(h, ctx), (h.bfloat16() * 2).to(h.dtype)))
                self.assertEqual(calls, shapes)


class CancelledChunkTests(PluginTestCase):
    def test_a_request_cancelled_while_its_captured_prompt_chunk_ran_ends_alone(self):
        # The graph settled the sequence's state as it ran and Core keeps none of its rows: commit() raised, which
        # ended the engine for every request. The sequence is closed and never kept for a later prompt.
        from types import SimpleNamespace
        model = template("model")
        for cancelled in (True, False):
            with self.subTest(cancelled=cancelled):
                kept, retired, marked, accepted = [], [], [], []
                pool = SimpleNamespace(keep=lambda handle, rows, kept=kept: kept.append(rows), length=lambda handle: 5)
                engine = object.__new__(model.ComposedModel)
                engine.pools, engine.kv_pools, engine.draft_pools, engine.pool = {}, [pool], [], pool
                engine.state_pools = [SimpleNamespace(accept=lambda *given, accepted=accepted: accepted.append(given))]
                engine.cache = SimpleNamespace(mark=lambda *given, marked=marked, **more: marked.append(given[1]),
                                               retire=lambda handle, tokens=None, retired=retired, **more:
                                               retired.append(tokens))
                engine.replay, engine._trim = False, lambda: None
                session = model.Session(1, SimpleNamespace(prompt=list(range(9)), output_tokens=4, replay=None))
                session.phase, session.rows, session.graphed = model.PREFILL, 5, True
                engine.commit([SimpleNamespace(session=session, accepted=0, terminal=False, cancelled=cancelled)])
                self.assertEqual((session.done, kept, marked), (0, [0], []) if cancelled else (5, [5], [5]))
                self.assertEqual(accepted, [])            # the graph settled the state itself
                engine.retire(session, "cancelled")
                self.assertEqual(retired, [None] if cancelled else [list(range(5))])


class PredictionTests(PluginTestCase):
    def test_a_round_slot_is_bound_with_its_requests_predicted_reply(self):
        """A request's predicted reply (StepRequest.prediction) goes to the round driver with the slot's tokens, for a
        drafter that drafts from one; a plain request and a replay draft nothing from it."""
        from types import SimpleNamespace
        model = template("model")
        bound = []
        rounds = SimpleNamespace(bind=lambda *arguments, **keywords: bound.append(keywords))

        def request(**extra):
            return SimpleNamespace(**{"sampling": {}, "output_tokens": 8, "stop_tokens": [], "logprobs": None,
                                      "replay": None, "plain": False, "prediction": None, **extra})
        for extra, want in (({"prediction": [5, 6, 7]}, [5, 6, 7]), ({}, None), ({"prediction": [5], "plain": True}, None),
                            ({"prediction": [5], "replay": [1, 2]}, None)):
            with self.subTest(extra=extra):
                composed = SimpleNamespace(slots=[], draft_head=None, rounds=rounds, width=2, replay=False)
                composed._capacity = lambda s, tokens: model.ComposedModel._capacity(composed, s, tokens)
                session = SimpleNamespace(slot=None, request=request(**extra), prompt=[1, 2, 3], pending=4, outputs=[4],
                                          handle=1, replayed=0)
                model.ComposedModel._bind(composed, session)
                self.assertEqual((bound[-1]["prediction"], bound[-1]["tokens"], bound[-1]["outputs"]),
                                 (want, [1, 2, 3, 4], 1))


class ReplayTests(PluginTestCase):
    """Option admission replay (core/src/runtime/README.md "Preemption by replay")."""

    def test_only_a_strict_engine_replays(self):
        model = template("model")
        self.assertTrue(model.replay_exact({"decode": "row-exact", "prompt": "exact"}))
        self.assertTrue(model.replay_exact({"decode": "declared", "prompt": "declared"}))
        for asked in (None, {"decode": "repeatable", "prompt": "repeatable"}, {"decode": "row-exact", "prompt": "row-exact"},
                      {"decode": "repeatable", "prompt": "exact"}):
            self.assertFalse(model.replay_exact(asked), asked)

    def test_a_replayed_slot_counts_its_accepted_tokens_and_grows_on_use(self):
        """A replay's round slot draws at output position replayed + its outputs, holds the pages of what its sequence
        holds and its next round (not its whole output), and pressure() grows it as Core's count of its tokens does,
        only while nothing lacks pages; held() prices it in KV bytes, never a constrained one."""
        from types import SimpleNamespace
        from crit_core.batch import UsePages
        model = template("model")
        bound, grown = [], []
        rounds = SimpleNamespace(bind=lambda *arguments, **keywords: bound.append((arguments, keywords)),
                                 grow=lambda slot, capacity: grown.append((slot, capacity)))
        pages = UsePages(7, 16, 112, step_rows=3)
        composed = SimpleNamespace(slots=[], draft_head=None, rounds=rounds, width=2, replay=True, reservations=pages,
                                   page=16, page_bytes=1000, cache=None)
        composed._capacity = lambda s, tokens: model.ComposedModel._capacity(composed, s, tokens)
        request = SimpleNamespace(sampling={}, output_tokens=30, stop_tokens=[], logprobs=None, replay=None, plain=False,
                                  prediction=None)
        # Its own prompt of 10 tokens, then 3 accepted tokens replayed; the replay prefill gave its next token.
        session = SimpleNamespace(slot=None, request=request, prompt=list(range(13)), pending=99, outputs=[99], handle=7,
                                  replayed=3, constrained=False, images=None)
        pages.open(7, 13, 30)
        model.ComposedModel._bind(composed, session)
        arguments, keywords = bound[-1]
        self.assertEqual(keywords["outputs"], 4)                    # output position: 3 replayed + 1
        self.assertEqual(arguments[5], 32)                          # 14 tokens and a 3-row round: 2 pages, not 46 rows
        session.slot = 0
        other = SimpleNamespace(slot=None, handle=8, constrained=True, images=None)
        pages.open(8, 60, 4)                                        # 64 rows: 4 pages
        self.assertEqual(model.ComposedModel.pressure(composed, [(session, 30), (other, 61)]), 0)
        self.assertEqual(grown, [(0, 46)])                          # 33 rows: 3 pages, within its 46 rows at most
        self.assertEqual(model.ComposedModel.pressure(composed, [(session, 40), (other, 63)]), 1000)
        self.assertEqual(grown, [(0, 46)])                          # 3 + 5 pages of 7: Core preempts, nothing grows
        self.assertEqual((model.ComposedModel.held(composed, session), model.ComposedModel.held(composed, other)),
                         (3000 + 0, 0))


if __name__ == "__main__":
    sys.exit(unittest.main())
