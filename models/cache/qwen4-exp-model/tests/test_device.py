"""qwen4-exp-model as a whole engine (crit_models.testing): a Qwen4Exp checkpoint against transformers'
log-probabilities and greedy choices of the same checkpoint."""
import json
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers, GREEDY = t.torch, t.transformers, t.GREEDY


QWEN4 = dict(vocab_size=256, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
             head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32,
             linear_value_head_dim=32, linear_conv_kernel_dim=4, num_experts=8, num_experts_per_tok=2,
             moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_count=4, hc_lowrank=16,
             ple_layer_ids=[2], ngram_vocab_size_base=48, seed=4321, split_ngram_parts=3, indexer_n_heads=2,
             indexer_kv_heads=1, indexer_head_dim=64, indexer_compress_ratio=4, output_gate_type="sigmoid",
             max_position_embeddings=4096, eos_token_id=2, rms_norm_eps=1e-6, tie_word_embeddings=False,
             rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                              "mrope_section": [4, 2, 2], "mrope_interleaved": True})


@unittest.skipIf(torch is None, "torch")
class StreamsTests(t.Layout):
    """The gated-streams layout: a Qwen4Exp checkpoint (four residual streams mixed for every block, gated delta-rule
    layers whose norm gate is a sigmoid, the second with hashed n-gram table rows ahead of it, a gated attention layer
    with an indexer, routed experts with a gated shared expert), its BF16 weights computed by transformers in FP32.
    The indexer's budget is past the engine's context here, so its attention reads every position."""
    plugin = HERE
    library = t.BASE + ["sequential-recurrence", "topk-router", "experts-reference", "expert-tensors",
                        "quantized-projections", "greedy-head-drafter"]
    use = {**t.USE, **t.MOE, "recurrence": "sequential-recurrence"}
    plugin_options = {"topk-router": {"score_before_selection": True, "renormalize": True}}
    reference_fp32 = on_average = sharp_routes = True
    budget = 8192

    @classmethod
    def checkpoint(cls, root):
        try:
            config = transformers.AutoConfig.for_model("qwen4_exp_text", indexer_budget=cls.budget, **QWEN4)
        except (KeyError, ValueError):
            return None
        model = transformers.AutoModelForCausalLM.from_config(config)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "norm" in name and name.endswith(".weight") and "linear_attn" not in name:
                    parameter.normal_(0.0, 0.1)   # zero-centred norms scale by 1 + weight: not all ones
                if name.endswith("A_log"):
                    parameter.copy_(torch.empty_like(parameter).uniform_(0.05, 1.0).log())
                if "ple.conv1d" in name:
                    parameter.normal_(0.0, 0.2)   # the reference starts the n-gram rows' convolution at zero
                if "ngram_embedding" in name:
                    parameter.normal_(0.0, 0.5)
        path = cls.save(model, root)
        cls.draft_layer(path, config)
        return path

    @classmethod
    def draft_layer(cls, path, config):
        """A draft layer in the checkpoint's own layout (transformers runs none for this architecture): its decoder
        layer and last mix copies of the attention layer's and the model's, its input maps random."""
        from safetensors.torch import load_file, save_file
        (shard,) = sorted(path.glob("*.safetensors"))
        tensors = load_file(str(shard))
        g = torch.Generator().manual_seed(3)
        last, hidden, streams = config.num_hidden_layers - 1, config.hidden_size, config.hc_count
        for name in [n for n in tensors if n.startswith(f"model.layers.{last}.")]:
            tensors["mtp.layers.0." + name[len(f"model.layers.{last}."):]] = tensors[name].clone()
        for name in [n for n in tensors if n.startswith("model.hyper_connection_mixer.")]:
            tensors["mtp." + name[len("model."):]] = tensors[name].clone()
        for name in ("fc_embedding", "fc_hidden"):
            tensors[f"mtp.{name}.weight"] = (torch.randn(hidden, hidden, generator=g) * 0.05).to(torch.bfloat16)
        tensors["mtp.pre_fc_norm_embedding.weight"] = (torch.randn(hidden, generator=g) * 0.1).to(torch.bfloat16)
        tensors["mtp.pre_fc_norm_hidden.weight"] = (torch.randn(streams * hidden, generator=g) * 0.1).to(torch.bfloat16)
        save_file(tensors, str(shard), metadata={"format": "pt"})

    def test_the_layout_composes_streams_ngram_rows_and_an_indexed_attention(self):
        model = self.engine.model
        self.assertEqual(model.residual.count, 4)
        self.assertEqual([len(layer.before) for layer in model.decoder], [0, 1, 0, 0])
        self.assertEqual(model.decoder[3].mixer.sparse, self.budget // 4 < model.kv_tokens // 4)
        self.assertEqual("index" in model.pools, model.decoder[3].mixer.sparse)
        self.assertIn("ngram", model.state_keys)
        self.assertEqual(model.facts()["block_selection"] is not None, model.decoder[3].mixer.sparse)

    def _exact_prompts(self):
        """The projections a captured chunk's padded rows keep their bits in: on a GPU quantized-projections in place
        of the dense plugin's GEMMs (which follow the row count); the class's own where it names others (a GGUF
        checkpoint's matrices, which quantized-projections does not read) and on the host."""
        if self.device == "cuda" and self.use.get("projections") == t.USE["projections"]:
            return {"projections": "quantized-projections"}
        return None

    def _chunk_exactness(self):
        """What the padded chunks ask of their rows with quantized-projections: row-exact prompts, each row's bits the
        same at every prompt length (its pinned GEMMs), which is what a padded bucket needs (with the test's 16-bit
        matrices quantized-projections keeps its prompt rows below strict's exact, and Core refuses that engine). None:
        the class's."""
        return {"decode": "row-exact", "prompt": "row-exact"} if self._exact_prompts() else None

    def _bucketed(self, use=None, **options):
        """An engine with prompt buckets and its captured chunks (model.prompts). A host device has no graphs: there
        the same padded chunks run with their calls made one by one (PromptGraphs.run_eager), counted as graph chunks."""
        cuda = self.device == "cuda"
        engine = self.load({**(self._exact_prompts() or {}), **(use or {})} or None,
                           exactness=self._chunk_exactness(), **options)
        graphs = engine.model.prompts
        if graphs is not None and not cuda:
            def run(sequence, frontier, tokens, before=(), after=None):
                bucket = next((b for b in graphs.buckets if b >= len(tokens)), None)
                if bucket is None:
                    return None
                graphs.counts["graph_chunks"] += 1
                return graphs.run_eager(sequence, frontier, tokens, bucket, before, after)
            graphs.graphs, graphs.run = dict.fromkeys(graphs.buckets), run
        return engine, graphs

    def test_captured_prompt_chunks_decode_what_eager_chunks_decode(self):
        # Every block of the layout runs inside a captured chunk: the n-gram rows read their windows of ids from the
        # chunk's batch (the ids before the chunk are its history) and the indexer plans a chunk's blocks on the
        # device, from the page table its pool staged. So chunks that fit a bucket replay its graph, padded, and
        # greedy replies are the eager engine's: of prompts shorter than a bucket, and of one in several chunks with
        # end tokens inside (its later chunks read the ids and the block keys of the ones before).
        mixer = self.engine.model.decoder[3].mixer
        if mixer.sparse and mixer.kernel is None:   # a chunk's blocks are scored by crit's kernel: refused by name
            refused = self.load(prompt_buckets="16")
            self.assertIsNone(refused.model.prompts)
            self.assertIn("IndexedAttention", refused.model.facts()["prompt_graphs"]["problems"][0])
            refused.close()
            self.engines.remove(refused)
            return
        graphed, graphs = self._bucketed(prefill_chunk=16, prompt_buckets="8,16")
        eager = self.load(self._exact_prompts(), exactness=self._chunk_exactness(), prefill_chunk=16)
        if self.device == "cuda":
            self.assertEqual((graphs.problems, sorted(graphs.graphs)), ([], [8, 16]))
        (long,) = self.prompts(1, 90)
        long[40], long[41], long[77] = 2, 2, 2
        for prompt in [*self.prompts(3, 5), long]:
            expected, _ = eager.generate(prompt, 10, stop_tokens=[], sampling=GREEDY)
            found, _ = graphed.generate(prompt, 10, stop_tokens=[], sampling=GREEDY)
            self.assertEqual(found, expected, len(prompt))
        self.assertGreaterEqual(graphs.counts["graph_chunks"], 9)   # 3 short prompts and the long one's 6 chunks
        self.assertEqual(graphs.counts["eager_chunks"], 0)
        for engine in (eager, graphed):
            engine.close()
            self.engines.remove(engine)

    def test_captured_prompt_chunks_carry_the_streams_the_mtp_layer_reads(self):
        # The MTP layer reads the residual's streams of the prompt's rows: a captured chunk returns them beside the
        # head rows, so a drafting engine captures its prompt chunks too (no refusal), and its greedy replies are the
        # eager drafting engine's, with the same drafts accepted (the MTP layer's prompt rows from the same streams).
        mixer = self.engine.model.decoder[3].mixer
        if mixer.sparse and mixer.kernel is None:
            self.skipTest("a chunk's indexer blocks need crit's kernel")
        drafting = {"drafter": "greedy-head-drafter"}
        graphed, graphs = self._bucketed(drafting, prefill_chunk=16, prompt_buckets="8,16", mtp=True)
        self.assertTrue(graphed.model.chunk_streams)
        self.assertIsNone(graphed.model.prompts_refused)
        if self.device == "cuda":
            self.assertEqual((graphs.problems, sorted(graphs.graphs)), ([], [8, 16]))
        eager = self.load({**(self._exact_prompts() or {}), **drafting}, exactness=self._chunk_exactness(),
                          prefill_chunk=16, mtp=True)
        (long,) = self.prompts(1, 90)
        for prompt in [*self.prompts(3, 5), long]:
            expected, expected_stats = eager.generate(prompt, 12, stop_tokens=[], sampling=GREEDY)
            found, found_stats = graphed.generate(prompt, 12, stop_tokens=[], sampling=GREEDY)
            self.assertEqual(found, expected, len(prompt))
            for key in ("accepted", "drafted", "rounds"):
                if isinstance(expected_stats, dict) and key in expected_stats:
                    self.assertEqual(found_stats.get(key), expected_stats[key], (key, len(prompt)))
        self.assertGreaterEqual(graphs.counts["graph_chunks"], 9)
        self.assertEqual(graphs.counts["eager_chunks"], 0)
        for engine in (eager, graphed):
            engine.close()
            self.engines.remove(engine)

    def test_a_prompt_in_several_steps_and_one_with_end_tokens_decode_as_whole(self):
        # The n-gram rows' ids before a chunk and the block keys' earlier positions come from the sequence: chunks of
        # 16 tokens decode what chunks of 64 decode; an end token inside a prompt stops the n-grams after it.
        (prompt,) = self.prompts(1, 90)
        prompt[40], prompt[41], prompt[77] = 2, 2, 2
        expected, _ = self.engine.generate(prompt, 10, stop_tokens=[], sampling=GREEDY)
        short = self.load(prefill_chunk=16)
        found, _ = short.generate(prompt, 10, stop_tokens=[], sampling=GREEDY)
        self.assertEqual(found, expected)
        logits = self.logits(prompt + expected)
        for i, token in enumerate(expected):
            row = logits[len(prompt) - 1 + i]
            self.assertGreaterEqual(float(row[token]), float(row.max()) - 0.25, (i, token, int(row.argmax())))
        short.close()
        self.engines.remove(short)


@unittest.skipIf(torch is None, "torch")
class IndexedStreamsTests(StreamsTests):
    """The same checkpoint with a budget of four blocks, so its attention reads the blocks its indexer picks: the index
    holds a row a block, and the raw keys of the open block are a window beside the recurrent states. The other
    layout, a row a position, is the same engine's over a kv_cache plugin that does not offer kv:stride."""
    budget = 16

    def by_position(self, **options):
        """An engine of the class's package whose index holds a row a position."""
        import shutil
        from crit_core.engine import load
        from crit_plugins.assemble import Registry
        package = self.package.parent / "by-position"
        if not package.is_dir():
            shutil.copytree(self.package, package)
            path = Path(Registry.discover(package / "plugins")["attention-state"]["folder"]) / "plugin.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["provides"].remove("kv:stride")
            path.write_text(json.dumps(manifest), encoding="utf-8")
        engine = load(package, self.model, self.configuration(self.selection(
            {"drafter": "greedy-head-drafter"} if options.get("mtp") else None, **options), self.exactness),
            device=self.device)
        self.engines.append(engine)
        self.assertEqual((engine.model.made_pools["index"].stride, "index-open" in engine.model.made_pools), (1, False))
        return engine

    def test_the_index_holds_a_row_a_block_and_the_open_block_is_a_state(self):
        model = self.engine.model
        pool = model.made_pools["index"]
        self.assertEqual((pool.stride, pool.page_rows * 4, model.decoder[3].mixer.open), (4, pool.page, "index-open"))
        self.assertIn("index-open", model.state_keys)
        wide = self.by_position()
        less = wide.info()["kv_bytes_per_token"] - self.engine.info()["kv_bytes_per_token"]
        self.assertEqual(less, 64 * 2 * 3 // 4)   # of a layer's 64 BF16 values a position, three rows in four

    def test_the_timed_prompt_steps_write_the_pools_own_rows(self):
        # The load's timing of a chunk at the deepest position fills the pools before it (model-template's
        # _measure_spans): the index at its rows, a row a block, not at the positions' slots.
        if str(self.device).split(":")[0] != "cuda":
            self.skipTest("a load times its prompt steps on a CUDA device")
        model = self.engine.model
        pool, written = model.made_pools["index"], []
        write = pool.write

        def seen(layer, slots, keys, values):
            written.append(int(slots.max()))
            return write(layer, slots, keys, values)
        pool.write = seen
        try:
            model._measure_spans()
        finally:
            del pool.write
        self.assertGreater(len(written), 3)
        self.assertLess(max(written), pool.stored_slots)

    def test_scores_and_replies_have_the_bits_of_a_row_a_position(self):
        # Whole prompts, prompts in chunks that end inside a block, and scores.
        for chunk in (64, 7):
            options = {} if chunk == 64 else {"prefill_chunk": chunk}
            by_block, wide = self.load(**options) if options else self.engine, self.by_position(**options)
            for prompt in self.prompts(4, 61):   # 61, 65, 69, 73 tokens
                for more in ([], [9], [9, 10], [9, 10, 11]):   # a prompt's end at every place of a block
                    self.assertEqual(by_block.generate(prompt + more, 9, stop_tokens=[], sampling=GREEDY)[0],
                                     wide.generate(prompt + more, 9, stop_tokens=[], sampling=GREEDY)[0])
                found, expected = (e.score(prompt, 1, self.score_path, top_k=4) for e in (by_block, wide))
                self.assertEqual((found.target, found.top), (expected.target, expected.top))

    def test_rejected_drafts_and_kept_prompts_have_the_bits_of_a_row_a_position(self):
        # Verify windows whose drafts are rejected at any place of a block, and prompts that continue a kept one from
        # a place inside a block (the prompt cache's marks).
        by_block = self.load({"drafter": "greedy-head-drafter"}, mtp=True)
        wide = self.by_position(mtp=True)
        plain = self.by_position()
        for prompt in self.prompts(4, 58):
            replies = [e.generate(prompt, 40, stop_tokens=[], sampling=GREEDY, prompt_cache=True)[0]
                       for e in (by_block, wide, plain)]
            self.assertEqual(replies[0], replies[1])
            self.assertEqual(replies[0], replies[2])
            for extra in range(1, 5):
                longer = prompt + replies[0][:20 + extra] + [7] * extra
                found = [e.generate(longer, 12, stop_tokens=[], sampling=GREEDY, prompt_cache=True)
                         for e in (by_block, wide, plain)]
                self.assertEqual(found[0][0], found[1][0])
                self.assertEqual(found[0][0], found[2][0])
        self.assertGreater(by_block.model.cache.counted["hits"], 0)


# A release's own spelling of the Qwen4Exp checkpoint and its draft layer (other prefixes, its layers numbered from 1,
# other part names), and the names rules a layout serving it would carry to map it back (the test's layout: Respelled).
RELEASE_SPELLING = [["^model\\.layers\\.(\\d+)\\.", "trunk.blocks.\\1.", 1], ["^model\\.", "trunk."],
                    ["^lm_head\\.", "trunk.head."], ["^mtp\\.", "draft."], ["_hyper_connection\\.", "_streams."],
                    ["hyper_connection_mixer\\.", "stream_mix."], ["\\.ple\\.", ".ngram."],
                    ["\\.linear_attn\\.", ".delta."], ["\\.self_attn\\.indexer\\.", ".self_attn.selector."],
                    ["\\.mlp\\.", ".moe."]]
RELEASE_NAMES = [["\\.moe\\.", ".mlp."], ["\\.self_attn\\.selector\\.", ".self_attn.indexer."],
                 ["\\.delta\\.", ".linear_attn."], ["\\.ngram\\.", ".ple."],
                 ["stream_mix\\.", "hyper_connection_mixer."],
                 ["_streams\\.", "_hyper_connection."], ["^draft\\.", "mtp."], ["^trunk\\.head\\.", "lm_head."],
                 ["^trunk\\.blocks\\.(\\d+)\\.", "model.layers.\\1.", -1], ["^trunk\\.", "model."]]


@unittest.skipIf(torch is None, "torch")
class RespelledStreamsTests(t.Respelled, StreamsTests):
    """The Qwen4Exp checkpoint with its draft layer under a release's own tensor names (RELEASE_SPELLING), which names
    rules map back (RELEASE_NAMES): every technique reads its tensors through the layout, so the engine keeps the
    reference."""
    spelling, names = RELEASE_SPELLING, RELEASE_NAMES


if __name__ == "__main__":
    unittest.main()
