"""What expert-offload decides from numbers alone: the tier its experts live in, the slots its cache gets, who serves a
miss, and the line that says what bounds an engine. Nothing here touches a device or a file."""
GIB = 1 << 30
CPU_FORMATS = ("nvfp4", "int4")
# The formats whose misses the CPU tier computes: its own bundles' (native), and a GGUF's experts as stored (in torch,
# gguf_experts.GgufCpuTier: gguf-rows' declared order on the host, joined after a synchronization)
MISS_FORMATS = CPU_FORMATS + ("gguf",)


def choose_tier(total_bytes, device_free, device_needs, host_free, margin, ram_headroom, forced="auto"):
    """device, ram or disk for experts of `total_bytes`: on the device when they fit beside the model's own needs and
    the margin, in host memory when it holds them beside its headroom, else in a file."""
    if forced != "auto":
        return forced
    if device_free is not None and total_bytes + device_needs + margin <= device_free:
        return "device"
    if total_bytes + ram_headroom <= host_free:
        return "ram"
    return "disk"


def cache_slots(free, margin, bundle_bytes):
    """Own slots of a device expert cache in every byte the device has free past the margin (a scratch slot beside)."""
    return max(0, (int(free) - int(margin)) // int(bundle_bytes) - 1)


# The CPU tier takes the misses where it computes a missed expert in under this share of the time the link copies
# one: beside the CPU tier every device row runs the declared order, slower than the tensor cores', and the tier
# needs its threads awake, so at equal times the link serves a round sooner and starts no slower after a pause.
# A short prompt chunk's misses go by the same share (the cache's prompt_cpu).
CPU_WINS = 0.8


def choose_misses(format, cpu_ready, forced="auto", measured=None):
    """cpu or link. The link where the CPU tier does not compute the format or is not built here (the native tier
    and the in-stream join), or where it is asked for. Else, on auto, whichever serves a missed expert sooner on
    this machine: measured {"cpu": us, "link": us}, what a missed expert adds to its layer on either way (pricing.miss_times),
    the CPU tier where it takes under CPU_WINS of the link's time. Without a measurement: the CPU tier where it is
    asked for or native (CPU_FORMATS); the link for GGUF experts, whose tier runs in torch behind a synchronization
    and is never timed (milliseconds an expert, and no round with a miss is captured)."""
    if forced == "link" or format not in MISS_FORMATS or not cpu_ready:
        return "link"
    if forced == "cpu" or not measured:
        return "cpu" if forced == "cpu" or format in CPU_FORMATS else "link"
    return "cpu" if measured["cpu"] < CPU_WINS * measured["link"] else "link"


def diagnosis(telemetry):
    """One line on what bounds the engine's experts, from its telemetry: hit rate, where misses went, who holds the
    device's memory (Core's census of it, crit_plugins.memory), the next lever."""
    cache = telemetry.get("expert_cache") or {}
    tier, path = telemetry.get("tier"), telemetry.get("misses")
    if tier == "device":
        return "every expert on the device: experts cost only the device's expert rows"
    reads, hits = cache.get("reads", 0), cache.get("hits", 0)
    if not reads:
        return f"{tier} tier, misses {path}: no decode routes yet"
    rate = hits / reads
    cpu = (telemetry.get("cpu_routes") or {}).get("routes", 0)
    fills = cache.get("fills", 0)
    line = (f"{tier} tier: hits {rate:.1%} of {reads:,} expert reads over {cache.get('slots', 0):,} slots; misses "
            f"{fills:,} copied over the link" + (f", {cpu:,} routes on the CPU" if path == "cpu" else ""))
    device = telemetry.get("device")
    if device:   # the cache is what the model leaves: its share of the device is the experts' first lever
        holders = ", ".join(f"{plugin} {held / GIB:.1f}" for plugin, held in device.get("holders") or ())
        line += (f"; of the device's {device['total'] / GIB:.1f} GiB the cache holds {device['cache'] / GIB:.1f}, the "
                 f"model's weights, pools and workspaces {device['model'] / GIB:.1f}"
                 + (f" ({holders})" if holders else "") + f", {device['free'] / GIB:.1f} are "
                 f"free (a GiB more for the cache is {GIB // device['bundle']:,} slots)")
        tensors = ", ".join("".join(f"[{n}]" for n in found["shape"]) + f" {found['dtype']} "
                            f"{found['bytes'] / GIB:.1f} of {found['plugin']}" for found in device.get("tensors") or ())
        if tensors:   # by shape: a table a pass gathers rows of, or a pool sized past what is served, shows here
            line += f"; its largest tensors: {tensors}"
    if rate < 0.8:
        line += ("; next lever: more slots (device memory the model can do without: tables it can read from the "
                 "host, pools sized past what it serves, weights held wider than stored), then more copies a round "
                 "(swaps); crit plugins offload --trace replays both in seconds")
    return line
