"""crit_kernels.shipped: the tuning tables a kernel folder carries (tunings/<capability>.json), applied only on the
compute capability they were swept on, after the engine's own tuning and before the default knobs; the sweep leaves out
the shapes they cover; `crit kernels ship` merges a sweep into them. Without a GPU."""
import json
from pathlib import Path
import sys

import pytest

from crit_kernels import build as kbuild
from crit_kernels import shipped
from crit_kernels import sweep as ksweep

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
from support import layouts  # noqa: E402

KERNEL = "mma-rows"
STRUCTURE = "decode-tile"
A = {"weights": 0, "N": 4096, "K": 4096}
B = {"weights": 1, "N": 1024, "K": 4096}
C = {"weights": 3, "N": 2048, "K": 2048}
SWEEP = {"source": "a" * 64, "device": "a GPU of capability 12.0", "capability": "12.0", "date": "2026-11-20"}


def _manifest():
    return kbuild.find(KERNEL)[1]


def _knobs(**given):
    return dict(kbuild.defaults(_manifest(), STRUCTURE), **given)


def _table(entries, sweeps=(SWEEP,), capability="12.0"):
    """A shipped table: entries [(key, knobs, sweep index)], each for every row count."""
    configs, table = [_knobs()], []
    for key, knobs, i in entries:
        if knobs not in configs:
            configs.append(knobs)
        table.append({"key": key, "rows": [1, 64], "config": configs.index(knobs), "sweep": i})
    return {"schema": kbuild.TUNING_SCHEMA, "kernel": KERNEL, "capability": capability, "sweeps": list(sweeps),
            "structures": {STRUCTURE: {"configs": configs, "table": table, "report": []}}}


def _tuning(entries, **fields):
    configs, table = [_knobs()], []
    for key, knobs in entries:
        if knobs not in configs:
            configs.append(knobs)
        table.append({"key": key, "rows": [1, 64], "config": configs.index(knobs)})
    return dict({"schema": kbuild.TUNING_SCHEMA, "kernel": KERNEL,
                 "structures": {STRUCTURE: {"configs": configs, "table": table}}}, **fields)


def _picked(tuning, key):
    t = tuning["structures"][STRUCTURE]
    found = [t["configs"][e["config"]] for e in t["table"] if e["key"] == key]
    return found[0] if found else None


def test_every_shipped_table_passes_check_tuning_against_its_kernel():
    """Every table in crit's kernel folders is a sweep's measurement of the current kernel.json's knobs: its file named
    by its capability, each entry keyed by its structure's key fields and naming a sweep with its provenance."""
    seen = 0
    for kid, (folder, manifest) in kbuild.manifests().items():
        for found in sorted((folder / shipped.FOLDER).glob("*.json")):
            seen += 1
            table = json.loads(found.read_text(encoding="utf-8"))
            assert table["kernel"] == kid and found.stem == str(table["capability"]), found
            kbuild.check_tuning(manifest, table)   # raises on a knob or value kernel.json no longer has
            assert table["sweeps"], found
            for sweep in table["sweeps"]:
                assert set(sweep) >= {"source", "device", "capability", "date"} and sweep["capability"] == found.stem
            for sid, t in table["structures"].items():
                spec = manifest["structures"][sid]
                assert t["configs"][0] == kbuild.defaults(manifest, sid), (found, sid)
                for e in t["table"]:
                    assert sorted(e["key"]) == sorted(spec["key"]), (found, sid, e)
                    assert 0 <= e["sweep"] < len(table["sweeps"])
                # a summation order is the shape's, never the row count's: a prompt's rows keep their bits as it grows
                for name in [n for n, knob in spec.get("knobs", {}).items() if knob.get("order")]:
                    held = {}
                    for e in t["table"]:
                        held.setdefault(json.dumps(e["key"], sort_keys=True), set()).add(t["configs"][e["config"]][name])
                    assert all(len(values) == 1 for values in held.values()), (found, sid, name, held)
    assert seen >= 0


def test_the_engine_tuning_comes_first_the_table_fills_what_it_lacks():
    table = _table([(A, _knobs(TILE=32), 0), (B, _knobs(TILE=16), 0)])
    mine = _tuning([(A, _knobs(TILE=64, READS=1))])
    got, taken = shipped.fill(_manifest(), mine, table)
    assert _picked(got, A) == _knobs(TILE=64, READS=1)   # the engine's own entry for A
    assert _picked(got, B) == _knobs(TILE=16)          # the table's for B, which the engine lacks
    assert _picked(got, C) is None                     # neither: the defaults (configuration 0)
    assert taken == {STRUCTURE: {shipped.shape_key(_manifest()["structures"][STRUCTURE], B)}}


def test_without_an_engine_tuning_the_table_comes_before_the_default_rules():
    manifest = _manifest()
    manifest = dict(manifest, structures=dict(manifest["structures"], **{STRUCTURE: dict(
        manifest["structures"][STRUCTURE], default_rows=[{"rows": [1, 64], "knobs": {"TILE": 32}}])}))
    got, _ = shipped.fill(manifest, None, _table([(A, _knobs(TILE=16), 0)]))
    table = got["structures"][STRUCTURE]["table"]
    assert table[0]["key"] == A and table[-1]["key"] is None


def test_a_table_applies_only_on_its_capability(monkeypatch, tmp_path):
    target = tmp_path / "12.0.json"
    target.write_text(json.dumps(_table([(A, _knobs(TILE=32), 0)])), encoding="utf-8")
    monkeypatch.setattr(shipped, "path", lambda folder, capability: tmp_path / f"{capability}.json")
    manifest = _manifest()
    here, where, taken = shipped.apply(KERNEL, manifest, None, capability="12.0")
    assert where == target and _picked(here, A) == _knobs(TILE=32) and taken
    other, where, taken = shipped.apply(KERNEL, manifest, None, capability="8.9")
    assert where is None and not taken and other == kbuild.default_tuning(manifest)
    monkeypatch.setattr(kbuild, "device_capability", lambda: None)   # no GPU to ask: no table
    assert shipped.apply(KERNEL, manifest, None)[1] is None


def test_a_table_that_fails_check_tuning_is_ignored_with_a_warning(monkeypatch, tmp_path, capsys):
    bad = _table([(A, _knobs(TILE=32), 0)])
    bad["structures"][STRUCTURE]["configs"][1]["TILE"] = 3   # a value kernel.json does not have
    (tmp_path / "12.0.json").write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setattr(shipped, "path", lambda folder, capability: tmp_path / f"{capability}.json")
    monkeypatch.setattr(shipped, "_warned", set())
    assert shipped.table(KERNEL, "12.0") == (None, None)
    assert "not used" in capsys.readouterr().err


def test_the_sweep_leaves_out_covered_shapes_and_writes_their_entries(monkeypatch):
    manifest = _manifest()
    table = _table([(A, _knobs(TILE=32), 0)])
    table["structures"][STRUCTURE]["report"] = [{"shape": A, "rows": 1, "tuned_us": 5.0, "sweep": 0}]
    monkeypatch.setattr(shipped, "table", lambda kernel_id, capability=None, root=None: (table, "tunings/12.0.json"))
    sets = {STRUCTURE: [dict(A, name="a"), dict(B, name="b")]}
    lines = []
    got, covered = ksweep._covered(KERNEL, manifest, [STRUCTURE], sets, None, lines.append, capability="12.0")
    assert [s["name"] for s in sets[STRUCTURE]] == ["b"] and "1 of 2 shapes covered" in lines[0]
    swept = _tuning([(B, _knobs(TILE=16))])
    tuning, report = ksweep._with_shipped(manifest, [STRUCTURE], swept, {"structures": {STRUCTURE: []}}, got,
                                          covered)
    assert _picked(tuning, A) == _knobs(TILE=32) and _picked(tuning, B) == _knobs(TILE=16)
    assert tuning["shipped"] == {STRUCTURE: [A]}
    library = (manifest["structures"][STRUCTURE].get("yardstick") or {}).get("library")
    assert report["structures"][STRUCTURE] == [{"shape": A, "rows": 1, "tuned_us": 5.0, "sweep": 0, "library": library,
                                                "shipped": True}]


def test_merge_takes_a_sweep_and_prefers_the_newest_source():
    manifest = _manifest()
    current = "c" * 64
    old = _table([(A, _knobs(TILE=32), 0), (B, _knobs(TILE=32), 0)])
    sweep = _tuning([(A, _knobs(TILE=16)), (C, _knobs(TILE=16))], source=current, device="a GPU",
                    capability="12.0", date="2026-11-25")
    report = {"structures": {STRUCTURE: [{"shape": C, "rows": 1, "tuned_us": 3.0}]}}
    table, stats = shipped.merge(manifest, old, sweep, report, current=current)
    assert stats[STRUCTURE] == {"added": 1, "replaced": 1, "kept": 1, "dropped": 0}
    assert _picked(table, A) == _knobs(TILE=16) and _picked(table, B) == _knobs(TILE=32)
    assert table["structures"][STRUCTURE]["report"] == [{"shape": C, "rows": 1, "tuned_us": 3.0, "sweep": 1}]
    assert [s["source"] for s in table["sweeps"]] == ["a" * 64, current]
    # an older source's sweep does not displace an entry swept on the current source, whatever its date
    late = _tuning([(A, _knobs(TILE=64, READS=1))], source="b" * 64, device="a GPU", capability="12.0",
                   date="2026-12-01")
    again, stats = shipped.merge(manifest, table, late, current=current)
    assert _picked(again, A) == _knobs(TILE=16) and stats[STRUCTURE]["kept"] == 3


def test_merge_skips_the_entries_a_sweep_copied_from_the_table():
    sweep = _tuning([(A, _knobs(TILE=16)), (B, _knobs(TILE=16))], source="c" * 64, device="a GPU",
                    capability="12.0", date="2026-11-25", shipped={STRUCTURE: [A]})
    table, stats = shipped.merge(_manifest(), _table([(A, _knobs(TILE=32), 0)]), sweep)
    assert _picked(table, A) == _knobs(TILE=32) and stats[STRUCTURE]["added"] == 1


def test_merge_refuses_a_tuning_without_its_provenance_or_from_another_capability():
    with pytest.raises(ValueError, match="written by hand"):
        shipped.merge(_manifest(), None, _tuning([(A, _knobs(TILE=16))]))
    other = _tuning([(A, _knobs(TILE=16))], source="c" * 64, device="a GPU", capability="8.9", date="2026-11-25")
    with pytest.raises(ValueError, match="capability 8.9"):
        shipped.merge(_manifest(), _table([]), other)


def test_merge_drops_table_entries_whose_knobs_no_longer_exist():
    old = _table([(A, _knobs(TILE=32), 0), (B, _knobs(TILE=32), 0)])
    old["structures"][STRUCTURE]["configs"].append(dict(_knobs(), TILE=3))
    old["structures"][STRUCTURE]["table"][1]["config"] = 2
    sweep = _tuning([(C, _knobs(TILE=16))], source="c" * 64, device="a GPU", capability="12.0", date="2026-11-25")
    table, stats = shipped.merge(_manifest(), old, sweep)
    assert stats[STRUCTURE]["dropped"] == 1 and _picked(table, B) is None and _picked(table, A) == _knobs(TILE=32)


def _plugin_load(monkeypatch, tmp_path, capability, tuned=True):
    from crit_plugins import kernels as pk
    (tmp_path / "12.0.json").write_text(json.dumps(_table([(A, _knobs(TILE=32), 0)])), encoding="utf-8")
    monkeypatch.setattr(shipped, "path", lambda folder, cap: tmp_path / f"{cap}.json")
    given = {}

    def load(name, tuning=None, shipped=True):
        given.update(tuning=tuning, shipped=shipped)
        return object()

    monkeypatch.setattr(kbuild, "device_capability", lambda: capability)
    monkeypatch.setattr(kbuild, "load", load)
    monkeypatch.setattr(pk, "declared", lambda folder, name: ({"name": name, "fallback": "torch"}, "toy"))
    pk.forget()
    try:
        assert pk.load_kernel(KERNEL, folder=tmp_path, tuned=tuned) is not None
        return given, pk.loaded()[KERNEL if tuned else KERNEL + pk.UNTUNED]
    finally:
        pk.forget()


def test_the_plugin_loader_records_the_shipped_table_on_its_capability(monkeypatch, tmp_path):
    given, record = _plugin_load(monkeypatch, tmp_path, "12.0")
    assert given["shipped"] is True and record["source"] == "tuned" and record["shipped"].endswith("12.0.json")
    given, record = _plugin_load(monkeypatch, tmp_path, "8.9")
    assert record["source"] == "built" and "shipped" not in record


def test_a_kernel_asked_for_untuned_takes_no_table(monkeypatch, tmp_path):
    given, record = _plugin_load(monkeypatch, tmp_path, "12.0", tuned=False)
    assert given["shipped"] is False and record["source"] == "built" and "shipped" not in record


def test_a_model_takes_the_entries_of_its_shapes_alone_each_shape_choosing_what_the_whole_table_chooses(monkeypatch):
    # The real table of this GPU's mma-rows, applied for a model meeting some of its keys: fewer configurations, and
    # for every row count of every key the model meets, the same knobs as the whole table gives (a lookup takes the
    # first entry of its key, and the entries keep their order).
    table, _ = shipped.table(KERNEL, "12.0")
    if table is None:
        pytest.skip("mma-rows carries no table for 12.0")
    manifest = _manifest()
    wanted = {sid: set(sorted(shipped.keys(table, sid))[::3]) for sid in manifest["structures"]}
    monkeypatch.setattr(shipped, "table", lambda *a, **k: (table, "tunings/12.0.json"))
    monkeypatch.setattr(shipped, "model_keys", lambda *a, **k: wanted)
    whole, _, _ = shipped.apply(KERNEL, manifest, None)
    mine, _, taken = shipped.apply(KERNEL, manifest, None, model="a checkpoint", matrices="its loaded matrices")
    assert shipped.apply(KERNEL, manifest, None, model="a checkpoint")[0] == whole   # no record: the whole table
    assert sum(len(t["configs"]) for t in mine["structures"].values()) < \
        sum(len(t["configs"]) for t in whole["structures"].values())

    def pick(tuning, sid, key, rows):
        t = tuning["structures"][sid]
        for e in t["table"]:
            if (e["key"] is None or shipped._key_text(e["key"]) == key) and e["rows"][0] <= rows <= e["rows"][1]:
                return t["configs"][e["config"]]
        return t["configs"][0]
    checked = 0
    for sid, keys in wanted.items():
        for key in keys:
            for rows in (1, 2, 7, 16, 64, 512, 4096):
                assert pick(mine, sid, key, rows) == pick(whole, sid, key, rows), (sid, key, rows)
                checked += 1
    assert checked


def test_a_model_without_a_checkpoint_there_takes_the_whole_table():
    table, _ = shipped.table(KERNEL, "12.0")
    if table is None:
        pytest.skip("mma-rows carries no table for 12.0")
    assert shipped.model_keys(KERNEL, _manifest(), table, "/no/such/checkpoint", "/no/such/record.json") is None


def test_an_engines_experts_take_their_format_from_the_checkpoint(tmp_path):
    # An engine's recorded matrices have no names and leave its experts' bundles out: the experts' shapes still meet
    # the entries of the format the checkpoint stores them in, not those of a guessed bf16.
    config = {"hidden_size": 256, "moe_intermediate_size": 128, "num_experts": 4, "num_experts_per_tok": 2}
    stored = {"weight": ("U8", (128, 128)), "weight_scale": ("F8_E4M3", (128, 16)), "weight_scale_2": ("F32", ()),
              "input_scale": ("F32", (1,))}
    layouts.shard(layouts.describe(tmp_path, {"config.json": config}) / "model.safetensors",
                  {f"model.layers.0.mlp.experts.0.up_proj.{suffix}": entry for suffix, entry in stored.items()})
    record = tmp_path / "record.json"
    record.write_text(json.dumps([{"N": 256, "K": 256, "format": "fp8"}]), encoding="utf-8")
    manifest = kbuild.find("grouped-experts")[1]
    found = shipped.model_keys("grouped-experts", manifest, {"structures": {}}, tmp_path, record)
    assert found is not None and {json.loads(k)["gate_up"] for k in found["fp4-tile"]} == {0, 1}
    assert not found["fp8-prompt"]
