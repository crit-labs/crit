"""crit profile's arithmetic (crit.profile): kernel families by name, GPU time and launches per token, and the time
between kernels from overlapping and gapped kernel intervals."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from crit.profile import PROFILE_FAMILIES, TEMPLATE_FAMILIES, crit_kernels, family, split, summarize  # noqa: E402
from crit.run.profile import ORDER  # noqa: E402

# The families a kernel.json's launch_families may name: those both profiles file under.
LAUNCH_FAMILIES = set(PROFILE_FAMILIES) & set(ORDER)


class ProfileTests(unittest.TestCase):
    def test_kernels_fall_into_their_families_by_name(self):
        self.assertEqual(family("void flash_fwd_splitkv_kernel<...>"), "attention")
        self.assertEqual(family("_window_kernel"), "attention")
        self.assertEqual(family("ampere_bf16_s16816gemm_bf16_128x64"), "gemm")
        self.assertEqual(family("crit::techniques::token_sampling::verify_kernel"), "sampling")
        self.assertEqual(family("rms_norm_kernel"), "norms")
        self.assertEqual(family("Memcpy DtoH (Device -> Pinned)"), "copies")
        self.assertEqual(family("something_new"), "other")

    def test_crit_kernels_take_their_templates_family(self):
        # The CUDA flash tile's names as torch's profiler reports them carry no attention word: a 30K-token prompt's
        # profile once filed a third of its kernel time under "other"
        manifests = {"a": (None, {"family": "attention", "launches": ["cw_window", "shared"]}),
                     "b": (None, {"family": "projections", "launches": ["crit::b::", "shared"]})}
        crit = crit_kernels(manifests)
        self.assertEqual(family("void (anonymous namespace)::cw_window<128, 64, 4, 1, 2, true, 0>("
                                "(anonymous namespace)::Params)", crit), "attention")
        self.assertEqual(family("void crit::b::(anonymous namespace)::tile<2>(crit::b::Args)", crit), "gemm")
        self.assertEqual(family("shared", crit), "other")   # two templates of two families: the patterns'

    def test_every_kernel_crit_launches_has_its_templates_family(self):
        from crit_kernels import build
        manifests = build.manifests(Path(__file__).resolve().parents[1] / "kernels")
        crit = crit_kernels(manifests)
        for kid, (_, manifest) in sorted(manifests.items()):
            if manifest["family"] not in TEMPLATE_FAMILIES:   # a starter template: the patterns'
                continue
            for name in manifest.get("launches") or ():
                called = name + "tile_kernel<64>(Args)" if name.endswith("::") else "void " + name + "<1>(Params)"
                owners = [k for k, entries in crit[0].items() if name in entries]
                if len({crit[1].get(k) for k in owners}) != 1:
                    continue
                with self.subTest(kernel=kid, name=name):
                    self.assertEqual(family(called, crit), (manifest.get("launch_families") or {}).get(name)
                                     or manifest.get("profile_family") or TEMPLATE_FAMILIES[manifest["family"]])
        for name in ("cw_window", "cw_merge", "cw_merge2", "_prefill_kernel", "_prompt_kernel", "select_kernel"):
            self.assertEqual(family(name, crit), "attention", name)

    def test_a_matrix_product_is_gemm_and_routing_is_only_choosing_routes(self):
        # A dense 27B's 30K prompt filed 2.2 s (6,608 launches) under "routing": int-block-experts' prompt GEMM, which
        # quantized-projections runs for dense NVFP4 matrices too, took its folder's family (experts). Its kernel.json
        # says what it computes (profile_family gemm); the exact names the profiler gave:
        from crit_kernels import build
        crit = crit_kernels(build.manifests(Path(__file__).resolve().parents[1] / "kernels"))
        traced = ("void crit::techniques::int_block::(anonymous namespace)::ws_kernel<128, 128, 2, 4, 64, 4, 8, 1>("
                  "crit::techniques::int_block::Matrix const*, crit::techniques::int_block::GemmJob const*, "
                  "crit::techniques::int_block::ActsFp4, crit::techniques::int_block::NativeOut, "
                  "crit::techniques::int_block::(anonymous namespace)::WsSplit, "
                  "crit::techniques::int_block::(anonymous namespace)::WsMaps)")
        self.assertEqual(family(traced, crit), "gemm")
        self.assertEqual(family("void crit::techniques::grouped_experts::gemm_kernel<1>(Args)", crit), "gemm")
        self.assertEqual(family("void crit::techniques::topk_routing::route_kernel<8>(Args)", crit), "routing")
        # By name: the products of the libraries' MoE layers are gemm, their routing routing.
        for name, want in (("fused_moe_kernel", "gemm"), ("cutlass::grouped_gemm_kernel<...>", "gemm"),
                           ("moe_align_block_size_kernel", "routing"), ("topkGatingSoftmax", "routing"),
                           ("expert_sort_kernel", "routing")):
            self.assertEqual(family(name, ({}, {})), want, name)
        manifests = build.manifests(Path(__file__).resolve().parents[1] / "kernels")
        for kid, (_, manifest) in manifests.items():   # a stated profile family is one the table has
            if "profile_family" in manifest:
                self.assertIn(manifest["profile_family"], PROFILE_FAMILIES, kid)

    def test_a_launch_its_kernel_json_files_under_copies_is_a_copy(self):
        # A device expert cache's copy-in (expert-directory's fill_kernel, reading bundles from mapped host memory)
        # took 74.5% of an offloaded engine's decode GPU time and was filed under its template's family: its
        # kernel.json's launch_families files it under copies, its plan stays routing.
        from crit_kernels import build
        crit = crit_kernels(build.manifests(Path(__file__).resolve().parents[1] / "kernels"))
        self.assertEqual(family("void (anonymous namespace)::fill_kernel<uint4>(Fill)", crit), "copies")
        self.assertEqual(family("void (anonymous namespace)::program_kernel<8>(Program)", crit), "copies")
        self.assertEqual(family("void (anonymous namespace)::plan_kernel(Plan)", crit), "routing")
        for kid, (_, manifest) in build.manifests(Path(__file__).resolve().parents[1] / "kernels").items():
            for entry, found in (manifest.get("launch_families") or {}).items():
                with self.subTest(kernel=kid, launch=entry):
                    self.assertIn(entry, manifest["launches"])
                    self.assertIn(found, LAUNCH_FAMILIES)
        # The declared family wins over the template's, whatever the launch's name says
        manifests = {"a": (None, {"family": "experts", "launches": ["load_kernel", "plan_kernel"],
                                  "launch_families": {"load_kernel": "copies"}})}
        self.assertEqual(family("plan_kernel", crit_kernels(manifests)), "routing")
        self.assertEqual(family("load_kernel<8>", crit_kernels(manifests)), "copies")
        self.assertEqual(family("load_kernel", (crit_kernels(manifests)[:2])), "routing")   # a two-part table

    def test_time_between_kernels_is_the_span_no_kernel_covers(self):
        # Two overlapping kernels (0-10, 5-12 us), a gap, one more (20-30 us): busy 22 us of a 30 us span.
        kernels = [("gemv_a", 0.0, 10.0), ("gemv_b", 5.0, 12.0), ("_window_kernel", 20.0, 30.0)]
        found = summarize(kernels, tokens=2)
        self.assertAlmostEqual(found["span_ms"], 0.030)
        self.assertAlmostEqual(found["between_kernels_ms"], 0.008)
        self.assertAlmostEqual(found["kernel_ms"], 0.027)
        self.assertEqual(found["launches"], 3)
        self.assertAlmostEqual(found["launches_per_token"], 1.5)
        self.assertEqual(list(found["families"]), ["gemm", "attention"])
        self.assertAlmostEqual(found["families"]["gemm"]["ms_per_token"], 0.0085)
        self.assertEqual(summarize([], 4)["span_ms"], 0.0)

    def test_the_first_output_token_splits_the_prompt_from_the_decode(self):
        prompt, decode = split([("a", 0.0, 5.0), ("b", 9.0, 11.0), ("c", 12.0, 13.0)], 10.0)
        self.assertEqual([k[0] for k in prompt], ["a", "b"])
        self.assertEqual([k[0] for k in decode], ["c"])


if __name__ == "__main__":
    unittest.main()
