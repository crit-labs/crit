# Dense layer offload

A planner predicts each placement's decode step from measured rates (the device's bandwidth from `crit eval probe`, the
pinned upload bandwidth and the host's GEMV rate on this machine), and the engine times the leading candidates for a few
real steps. The entry supplies the planner; running a plan is the engine's.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## Worked example

From `code/`:

```python
from planner import DEVICE, HOST, STREAM, candidates, predict

# Eight 10-byte layers, room for 50 bytes: device 1, upload 0.5 and host 0.25 bytes per ns, 5 ns per host run.
m = {"device_gbs": 1.0, "upload_gbs": 0.5, "host_gbs": 0.25, "host_layer_ns": 5.0}
plans = candidates([10] * 8, 50, m)
assert [p[0] for p in plans] == ["stream", "host"]
assert plans[0][3] == 3 * 10 + 5 * 20       # 3 resident, 5 streamed at max(10, 20) each, two slots of 10 bytes
assert plans[1][3] == 5 * 10 + 3 * 40 + 5   # 5 resident, one run of 3 host layers
m["upload_gbs"] = 0.05                       # a slow link: host execution ranks first
assert candidates([10] * 8, 50, m)[0][0] == "host"
assert predict([10, 10], [HOST, HOST], m) == 85 and predict([10], [DEVICE], m) == 10
```

## Validation

`test_reusable_techniques.py` checks the planner's candidates and predictions.
