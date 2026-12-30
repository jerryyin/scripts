"""Multi-arm Petit comparisons and checkpoint-backed joint and residual experiments. No serving defaults."""

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import time
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ARMS = {"decode": ("off", "routed", "shared", "joint"),
        "prompt": ("unchanged", "prologue", "shared", "joint")}
PHASES = ("check", "timed", "diagnostic")
FIELDS = ("input", "slots", "sends", "incoming", "intermediate", "wire", "routed", "codec", "down",
          "add", "post", "next")
OUTPUTS = {"decode": ("routed", "add", "post", "next"), "prompt": ("add", "post", "next")}
_FIXED = dict(policy="local", capacity=32768, ranks=8, seed=0, warmup=10, iters=50,
              reps={"decode": 4, "prompt": 3}, calls={"decode": 1, "prompt": 4},
              switches={"TOKENSPEED_PETIT_SHARE_INPUT": "0"})


RESIDUAL = "EXPERIMENT residual"
PAIR = ("off", "reader")
# Before Engram, the CED split, after its source, and before final norm.
STOPS = (0, 13, 19, 20, 39)
PROJECTION_FIELDS = ("mixes", "quantized", "qkv")
RESIDUAL_FIELDS = FIELDS + PROJECTION_FIELDS
_RESIDUAL = dict(stops=list(STOPS), arms=list(PAIR), ends=["boundary", "next"], delay_rank=3, delay_ms=50)


def require(ok, message):
    if not ok:
        raise ValueError(f"EXPERIMENT {message}")


def experiment_inputs():
    """Read the caller's JSON and check the fixed EP8 case layout before using any recorded values."""
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate PETIT_EXPERIMENT_INPUTS key")
        return obj

    def vector(row):
        return isinstance(row, list) and len(row) == 8 and all(type(n) is int and 0 < n <= 32768 for n in row)

    def digest(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)

    path = os.environ.get("PETIT_EXPERIMENT_INPUTS")
    require(path, "set PETIT_EXPERIMENT_INPUTS to the experiment JSON file")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (OSError, ValueError) as error:
        raise ValueError(f"EXPERIMENT cannot read PETIT_EXPERIMENT_INPUTS: {error}") from error
    require(isinstance(data, dict) and set(data) == {"COMMON_MIX", "COMMON_PLANS", "COMMON_COUNTS", "DECODE", "INPUTS"},
            "wrong PETIT_EXPERIMENT_INPUTS fields")
    mix = data["COMMON_MIX"]
    require(isinstance(mix, dict) and list(mix) == [f"mix{i}" for i in range(4, 9)], "wrong COMMON_MIX order")
    for i, (name, entry) in enumerate(mix.items(), 4):
        require(isinstance(entry, list) and len(entry) == 4 and isinstance(entry[0], str)
                and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]\.[0-9]{6}", entry[0])
                and all(vector(row) for row in entry[1:]), f"bad COMMON_MIX {name}")
        stamp, full, new, running = entry
        require(sum(eligible_rows("prompt", n) for n in full) == i and len(set(full)) > 1
                and all(p + 6 * d <= n for n, p, d in zip(full, new, running)), f"wrong {name} ranks")
        mix[name] = (stamp, full, new, running)
    edge = mix["mix7"][1]
    require(edge[3] < 26934 and all(n > 26934 for r, n in enumerate(edge) if r != 3), "wrong mix7 edge rank")
    plans = data["COMMON_PLANS"]
    require(isinstance(plans, dict) and list(plans) == ["placed", "replanned"]
            and all(digest(v) for v in plans.values()) and plans["placed"] != plans["replanned"], "bad COMMON_PLANS")
    require(digest(data["COMMON_COUNTS"]), "bad COMMON_COUNTS")
    decode = data["DECODE"]
    require(isinstance(decode, list) and len(decode) == 14
            and all(vector(row) and min(row) < max(row) == width for width, row in enumerate(decode, 71)),
            "wrong DECODE ranks or bucket order")
    data["DECODE"] = tuple(map(tuple, decode))
    inputs = data["INPUTS"]
    keys = ("index", "config", "placement", "counts")
    require(isinstance(inputs, dict) and set(inputs) == {"checkpoint", *keys}
            and isinstance(inputs["checkpoint"], str)
            and re.fullmatch(r"[^/@\s]+/[^/@\s]+@[0-9a-f]{40}", inputs["checkpoint"])
            and all(digest(inputs[k]) for k in keys), "bad INPUTS")
    return data


def experiment_settings(residual):
    fixed = dict(_FIXED, inputs=experiment_inputs()["INPUTS"])
    return dict(fixed, **_RESIDUAL) if residual else fixed


def __getattr__(name):
    # Existing fixture writers import these attributes. Ordinary imports need no experiment file.
    if name in ("FIXED", "RESIDUAL_SETTINGS"):
        return experiment_settings(name == "RESIDUAL_SETTINGS")
    if name in ("DECODE", "INPUTS"):
        return experiment_inputs()[name]
    raise AttributeError(name)


def cases(pl, kind, *, residual=False):
    inputs = experiment_inputs()
    for moved in (False, True):
        if kind == "decode":
            for requests in inputs["DECODE"]:
                live = [6 * b for b in requests]
                n = max(live)
                if residual or not moved or n == 468:
                    yield dict(case=str(n), moved=moved, rows=[n] * 8, counts=[n] * 8,
                               live=live, layers=list(range(40)))
        else:
            for n in (26933, 26934, 26935, 32767, 32768):
                yield dict(case=f"equal{n}", moved=moved, rows=[n] * 8, counts=[n] * 8, live=[n] * 8, layers=[9])
            for name, rows, counts in pl.common_vectors():
                yield dict(case=name, moved=moved, rows=rows, counts=counts, live=rows,
                           layers=[29 if rows != counts else 9])


def rotation(phase, reps, index, arms, ends):
    """Rotate the first arm and alternate endpoint order by case and repetition."""
    if phase == "check":
        return
    for rep in range(reps):
        offset = (index + rep) % len(arms)
        order = ends[::-1] if (index + rep) % 2 else ends
        for end in (("diagnostic",) if phase == "diagnostic" else order):
            for arm in arms[offset:] + arms[:offset]:
                yield rep, end, arm


def comparison_axes(kind, residual):
    if residual:
        return PAIR, _RESIDUAL["ends"]
    return ARMS[kind], ("post", "next")


def schedule(kind, phase, index, *, residual=False):
    arms, ends = comparison_axes(kind, residual)
    yield from rotation(phase, _FIXED["reps"][kind], index, arms, ends)


def eligible_rows(kind, n):
    return n in range(432, 499, 6) if kind == "decode" else 26934 <= n <= 32768


def expected(kind, arm, n, maximum):
    decode = kind == "decode"
    eligible = eligible_rows(kind, n)
    mode = arm if eligible else ARMS[kind][0]
    packed = mode in ("shared", "joint")
    serial = mode == "joint" or (packed and not decode)
    if decode and mode in ("joint", "routed"):
        route = "JointDecode"
    elif not decode and eligible:
        route = "JointPrompt" if mode in ("prologue", "joint") else "FusedPrompt"
    else:
        route = "ordinary"
    if route != "ordinary":
        grids = [["Stage12Combine", 256]]
    elif 0 < n <= 1024:
        grids = [["Stage12", 256], ["Combine", 128]]
    else:
        grids = [["Stage1", 256], ["Stage2", 1024 if n >= 16384 else 1280], ["Combine", 256 if n else 128]]
    dense = []
    if packed:
        for tile, cols in zip((64, 96) if decode else (128, 128), (36, 40)):
            dense.append([kind, ((n + tile - 1) // tile) * cols])
    return dict(mode=mode, route=route, i8=n >= 4096, capable=maximum >= 4096,
                launches=grids + dense if serial else dense + grids,
                shared=("main" if serial else "aux") if n else "idle")


def residual_launch(kind, arm, case, rank):
    n = case["rows"][rank]
    maximum = max(case["counts"])
    launch = expected(kind, ARMS[kind][0], n, maximum)
    eligible = eligible_rows(kind, n) and (kind == "decode" or case["rows"] == case["counts"])
    readers = [i for i in case["layers"] if i not in STOPS and eligible and arm == "reader"]
    posts = []
    for i in case["layers"]:
        if not n:
            posts.append("idle")
        elif i in STOPS or 1536 < n < 4096:
            posts.append("post")
        else:
            posts.append("mega" if n <= 768 else "shifted")
    return dict(launch, mode="reader" if readers else "off", readers=readers, posts=posts,
                qkv=[i for i in case["layers"] if n and i != 39])


def counts(pl, paths):
    inputs = experiment_inputs()["INPUTS"]
    import torch
    if len(paths) == 1 and paths[0].endswith(".json"):
        export = json.loads(Path(paths[0]).read_text())
        require(export["experiment"] == "EXPERIMENT joint" and export["kinds"] == ["decode", "prefill"],
                "wrong counts export")
        data = torch.tensor(export["counts"], dtype=torch.int64)
    else:
        data = torch.stack([torch.stack([pl.load_counts([str(f)], kind) for kind in ("decode", "prefill")])
                            for f in pl.count_files(paths)])
    require(data.shape == (8, 2, 40, 384) and pl.output_digest([data]) == inputs["counts"],
            "need complete per-layer decode and prefill counts in DP0–7 order")
    return data


class Checkpoint:
    def __init__(self, pl, root, plan):
        inputs = experiment_inputs()["INPUTS"]
        self.root = Path(root)
        index = self.root / "model.safetensors.index.json"
        for key, path in (("index", index), ("config", self.root / "config.json"), ("placement", plan)):
            require(pl.dist_timing.file_sha256(path) == inputs[key], f"wrong {key}")
        self.files = json.loads(index.read_text())["weight_map"]
        self.config = json.loads((self.root / "config.json").read_text())["text_config"]
        self.plan = plan

    @contextmanager
    def tensors(self):
        from safetensors import safe_open
        with ExitStack() as stack:
            shards = {}

            def get(key):
                path = self.root / self.files[key]
                if path not in shards:
                    shards[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                return shards[path].get_tensor(key)

            yield get


def load_shared(get, i, mlp):
    for linear, names in ((mlp.gate_up_proj, ("w1", "w3")), (mlp.down_proj, ("w2",))):
        for part, name in enumerate(names):
            prefix = f"layers.{i}.ffn.shared_experts.{name}"
            for param, suffix in ((linear.weight, ".weight"), (linear.weight_scale_inv, ".scale")):
                param.weight_loader(param, get(prefix + suffix), *((part,) if len(names) == 2 else ()))
        linear.quant_method.process_weights_after_loading(linear)


def load_expert(get, i, expert, layer, slot):
    import torch
    for name, weight, scale in (("w1", layer.w13_weight[slot, :2304], layer.w13_weight_scale[slot, :2304]),
                                ("w3", layer.w13_weight[slot, 2304:], layer.w13_weight_scale[slot, 2304:]),
                                ("w2", layer.w2_weight[slot], layer.w2_weight_scale[slot])):
        prefix = f"layers.{i}.ffn.experts.{expert}.{name}"
        for suffix, dst in ((".weight", weight), (".scale", scale)):
            src = get(prefix + suffix)
            require(src.shape == dst.shape and src.element_size() == 1, prefix + suffix)
            dst.copy_(src.view(torch.uint8))


def load_attention(pl, model, get, index, device):
    """The following attention's real merged TP1 projection and checkpoint scales."""
    import torch
    from tokenspeed.runtime.layers.quantization import Fp8Config

    quant = model.v41_mxfp8_config(Fp8Config.from_config(dict(pl.SHARED_EXPERT_QUANT)))
    attn = model.DeepseekV41Attention.__new__(model.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)
    prefix = f"layers.{index}.attn"
    with torch.device(device):
        linear = attn.wq_a_wkv = model._merged(5120, [1280, 512], torch.bfloat16, quant, f"model.{prefix}.wq_a_wkv")
    for part, name in enumerate(("wq_a", "wkv")):
        for param, suffix in ((linear.weight, "weight"), (linear.weight_scale_inv, "scale")):
            param.weight_loader(param, get(f"{prefix}.{name}.{suffix}"), part)
    linear.quant_method.process_weights_after_loading(linear)
    return attn


def build_layer(pl, mod, rt, ckpt, i, rank, device, stream, *, model=None):
    row, experts = pl.placement_row(ckpt.plan, i, 416)
    require(experts == 384, "wrong logical expert count")
    with ckpt.tensors() as get:
        def weights(layer, profile, rank, world_size, slot_experts):
            for slot, expert in enumerate(slot_experts.view(8, 52)[rank].tolist()):
                load_expert(get, i, expert, layer, slot)

        with patch.object(mod, "_weights", weights):
            moe, placement = mod._placed_petit_layer(
                rt, mod._PROFILES["dsv41_flash_r32"], 384, row, rank, 8, device, 32768, capacity=32768)
        moe.eplb_route_hash = rt.v4.petit_eplb_route_hash(*moe.eplb_routing, layer_index=i)
        moe.experts.overlaps_shared_experts = True
        moe.experts.supports_deferred_cuda_finalize = False
        moe.shared_experts, = pl.build_shared_experts(
            1, 5120, device, rank, load=lambda _, mlp: load_shared(get, i, mlp))
        moe.stream_fork = rt.v4.StreamFork(stream)
        hc = [get(f"layers.{i}.hc_ffn_{key}").to(device) for key in ("fn", "scale", "base")]
        key = f"layers.{i + 1}.attn_norm.weight" if i < 39 else "norm.weight"
        norm = SimpleNamespace(weight=get(key).to(device), variance_epsilon=ckpt.config["rms_norm_eps"])
        layer = SimpleNamespace(i=i, moe=moe, placement=placement, row=row, hc=hc, norm=norm,
                                layer=moe.experts.layer)
        if model is not None:
            layer.decoder = mod._residual_decoder(rt, model, moe, rank, i)
            layer.attn = layer.join = None
            if i != 39:
                layer.attn = load_attention(pl, model, get, i + 1, device)
                fn, scale, base = [get(f"layers.{i + 1}.hc_attn_{k}").to(device) for k in ("fn", "scale", "base")]
                layer.join = model.prepare_mhc_shifted_weight(fn), scale, base
                require(layer.join[0] is not None and model._quantize_attention_input(
                    layer.attn.wq_a_wkv.quant_method, layer.join[0], None), "missing prepared FP8 join")
        return layer


def shifted(row):
    # Exchange neighboring EP ranks. A one-rank roll would exclude every original
    # rank-7 expert when making destination 0 empty on both maps.
    return row.view(4, 2, 52).flip(1).flatten()


def move(rt, layers, rank):
    import torch
    import torch.distributed as dist
    group = dist.new_group(list(range(8)))
    for layer in layers:
        state = layer.layer._moe_backend_state
        tensors = state.slot_tensors()
        placement = layer.placement
        target = shifted(layer.row)

        def pointers():
            return [t.data_ptr() for t in (*state.slot_tensors(), placement.logical_to_all_physical_map,
                                            placement.logical_to_all_physical_map_num_valid)]

        def sample():
            return torch.stack([t.view(52, -1).view(torch.uint8)[:, :64] for t in state.slot_tensors()])

        original = pointers()
        local = sample()
        samples = [torch.empty_like(local) for _ in range(8)]
        dist.all_gather(samples, local)
        updater = rt.ExpertLocationUpdater(placement, {0: tensors}, process_group=group,
                                           peer_ranks=tuple(range(8)), ep_rank=rank,
                                           all_to_all_ep=True, num_groups=None, num_nodes=1)
        updater.prewarm()
        moves = rt.plan_slot_moves(layer.row, target, ep_rank=rank, ep_rank_nodes=(0,) * 8, num_local=52)
        require(moves.recv, "no packed receives")
        updater.apply((0,), target[None, :], {0: moves})
        require(pointers() == original and placement.physical_to_logical_map_cpu[0].equal(target)
                and torch.equal(sample(), samples[rank ^ 1]) and not torch.equal(local, samples[rank ^ 1]),
                "failed in-place move")
        layer.row = target
    dist.barrier()


def draw(pl, rt, data, layer, rank, n, live, kind, device, exclude=None):
    import torch
    i = layer.i
    gen = torch.Generator().manual_seed(1009 * i + rank)
    weight = pl.count_weight(data[rank, int(kind == "prompt")], i, 384)
    if exclude is not None:
        weight[exclude] = 0
    ids = pl.draw_counts(weight, None, n, 6, gen).int()
    scores = torch.rand((n, 6), generator=gen) + 0.5
    weights = (scores * (1.5 / scores.sum(1, keepdim=True))).to(device)
    slots = pl.replica_router(layer.row, 384, "hash", i, rank, 8, pl.ts_replica_ops())(ids).int()
    logical = ids.to(device)
    topk = rt.StandardTopKOutput(weights, logical, None)
    layer.moe._compute_topk_output = lambda *_: topk
    sends = torch.bincount(slots[:live].long().flatten(), minlength=416).int()
    return SimpleNamespace(ids=logical, weights=weights, slots=slots.to(device), sends=sends.to(device))


def verify_route(module, calls, expected_launch, n):
    """Inspect the objects submitted to kernel[grid], including the two single-launch schedules."""
    require(calls, "missing routed launch")
    first = calls[0][1]
    name = next((key for key in ("JointDecode", "JointPrompt", "FusedPrompt")
                 if isinstance(first, getattr(module, key))), "ordinary")
    writer = first if first.kFuseStage2 else calls[1][1]
    require(name == expected_launch["route"] and first.TokenDispatch.kSourceRankFlags == (int(n >= 4096) << 31)
            and writer.kRouteI8Capable == expected_launch["capable"], "wrong schedule or return codec")
    if name != "ordinary":
        require(first.kStage1TileCount == first.kK256Tiles == 9 and first.kNumWarps == 8,
                "wrong fused launch geometry")
        if name == "JointDecode":
            require(first.kJointDecode and first.DecodeCombine.kReducers == 256, "wrong decode reducer")
        else:
            require(first.Reducer.kRouteI8, "wrong prompt reducer")
    require([grid for grid, _ in calls] == [g for g in expected_launch["launches"] if g[0][0].isupper()],
            "wrong routed launch grid")


class Submission:
    def __init__(self, kernel, call):
        self.kernel, self.call = kernel, call

    def __getitem__(self, grid):
        return lambda *args, **kw: self.call(self.kernel[grid], grid, args, kw)

    def __getattr__(self, name):
        return getattr(self.kernel, name)


@contextmanager
def eager_padding(run, launch):
    """Use Petit's own pre-launch clear for an ordinary padded eager reference."""
    import torch
    if (run.kind != "decode" or run.live == run.n or launch["route"] != "ordinary"
            or torch.cuda.is_current_stream_capturing()):
        yield
        return

    # Serving pads only graph replays. Enable startup's eager path just for
    # the clear, before Combine, never for the model or a self-zeroing reducer.
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    clear = run.mod.petit._zero_filler_rows
    calls = []

    def warm_clear(out, n):
        calls.append(n)
        with kernel_warmup(enabled=True):
            clear(out, n)

    with patch.object(run.mod.petit, "_zero_filler_rows", warm_clear):
        yield
    require(calls == [run.n], f"ordinary padded eager clear rows={calls} expected={[run.n]}")


@contextmanager
def observe(run, layer, launch, snapshot, mark):
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, joint_decode, joint_prompt, mm

    main = torch.cuda.current_stream().cuda_stream
    aux = layer.moe.stream_fork.aux_stream.cuda_stream
    seen, routes, dense = [], [], []
    values = {}
    n = run.n

    def event(key):
        if mark:
            mark(key, layer.i)

    def submit(name):
        def call(fn, grid, args, kw):
            if "join" in values and "posts" in launch:
                # The following QKV projection uses the dense owners too.
                return fn(*args, **kw)
            stream = torch.cuda.current_stream().cuda_stream
            require(len(grid) == 1 and grid[0] > 0, "wrong launch dimensions")
            if name[0].isupper():
                kernel = args[-1]
                require(stream == main and kw["num_warps"] == kernel.kNumWarps, "wrong stream or waves")
                routes.append(([name, grid[0]], kernel))
                seen.append([name, grid[0]])
                label = name
            else:
                require(stream == (main if launch["shared"] == "main" else aux), "wrong projection stream")
                start = 5 if name in ("decode", "native") else 7
                dense.append(list(args[start:start + 3]))
                label = "gate" if len(dense) == 1 else "down"
                if name in ARMS:
                    seen.append([name, grid[0]])
                    require(kw["num_warps"] == 4 and not kw["enable_fp_fusion"], "wrong projection flags")
                    if name == "prompt" and label == "down":
                        require(args[4] is values["routed"] and args[6] is None, "wrong fused add")
                        if snapshot:
                            values["down"] = torch.empty_like(args[4])
                            args = (*args[:6], values["down"], *args[7:])
                else:
                    require(not routes and launch["mode"] not in ("joint", "shared"), "unexpected native path")
                    m, cols, _ = dense[-1]
                    tiles = math.ceil(m / kw["BLOCK_M"]) * math.ceil(cols / kw["BLOCK_N"])
                    require(grid[0] == tiles * kw["SPLITS" if name == "native" else "SPLIT_K"],
                            "wrong native grid")
            event(label + ".start")
            result = fn(*args, **kw)
            event(label + ".end")
            return result
        return call

    def record(owner, name, key):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            result = original(*args, **kwargs)
            if key == "projection":
                values["codec"] = result[1]
            elif key == "activation":
                values["codec"] = (*values["input"], args[0], *result)
            else:
                values[key] = result
            if n and (key == "down" or (key == "projection" and run.kind == "prompt")):
                event("shared")
            if key in ("routed", "join"):
                event(key)
            return result

        stack.enter_context(patch.object(owner, name, wrapper))

    with ExitStack() as stack:
        for name in ("Stage1", "Stage2", "Stage12", "Stage12Combine", "Combine"):
            key = "MegaMoE" + name
            stack.enter_context(patch.object(run.module, key, Submission(getattr(run.module, key), submit(name))))
        for owner, name, key in ((joint_decode, "joint_decode_projection", "decode"),
                                 (joint_prompt, "joint_prompt_projection", "prompt"),
                                 (mm, "gluon_mm_mxfp8_gfx950", "native"),
                                 (decode, "gluon_mm_mxfp8_decode_gfx950", "small")):
            stack.enter_context(patch.object(owner, name, Submission(getattr(owner, name), submit(key))))
        record(layer.moe, "_forward_routed_experts", "routed")
        record(layer.moe, "_forward_shared_experts", "down")
        record(layer.moe, "_normal_expert_rows", "join")
        record(run.model, "v41_quantize_fp8", "input")
        record(run.model, "silu_and_mul_quantize_fp8_group32", "activation")
        record(run.rt.v4, "joint_" + run.kind + "_shared", "projection")
        with eager_padding(run, launch):
            yield values
    verify_route(run.module, routes, launch, n)
    require(seen == launch["launches"] and dense == ([[n, 4608, 5120], [n, 5120, 2304]] if n else []),
            f"wrong launches {seen}, {dense}, expected {launch}")
    require(len(values.get("codec", ())) == (5 if n else 0), "missing group-32 intermediates")


def ordered_sum(mod, wire, i8):
    import torch
    total = torch.zeros((len(wire), 5120), dtype=torch.float32, device=wire.device)
    for route in wire.unbind(1):
        if i8:
            total.add_(mod._route_output_module().RouteI8DequantizeReference(route[:, :5120], route[:, 5120:]))
        else:
            total.add_(route.view(torch.bfloat16).float())
    return total.bfloat16()


class Progress:
    def __init__(self, run):
        import torch
        self.run = run
        self.layout = layout = run.module._MegaMoESolution(run.workspace.config._solution_id).Workspace
        self.raw = run.workspace.heap.local_tensor().view(torch.uint8)
        self.slot = layout.kRankSymBufferBase + run.rank * layout.kSlotStride
        offset = self.slot + layout.kRouteOutputSlotOffset
        self.wire = self.raw[offset:offset + layout.kRouteOutputBytes].view(32768, 6, 10240)
        self.entries = self.words(layout.DirectPushEntryCountOffset(run.rank, 0), 256)
        self.decode = self.words(layout.kLocalOffsetBase + run.module.JointDecode.kEntry, 1)
        self.prompt = self.words(layout.kLocalOffsetBase + run.module.FusedPrompt.kEntry, 1)
        self.epoch, self.d, self.p = self.entries[0].item(), self.decode.item(), self.prompt.item()

    def words(self, offset, length):
        import torch
        return self.raw[offset:offset + 4 * length].view(torch.int32)

    def check(self, launch, layers, repeats):
        import torch
        import torch.distributed as dist
        run, layout = self.run, self.layout
        run.mod._wait_or_hang(torch.cuda.current_stream().record_event(), 180,
                              RESIDUAL if run.residual else "EXPERIMENT joint")
        calls = len(layers) * repeats
        self.epoch += calls
        self.d += 256 * calls * (launch["route"] == "JointDecode")
        self.p += 256 * calls * (launch["route"] in ("JointPrompt", "FusedPrompt"))
        e, r = self.epoch, run.rank
        require(self.entries.tolist() == [e] * 256 and self.decode.item() == self.d and self.prompt.item() == self.p
                and self.words(layout.DirectPushEpochGateOffset(r), 1).item() == e, "lost progress")
        for offset in (layout.DirectPushLaunchReadyOffset(r, 0), layout.XGpuEpochSignalOffset(r, 0)):
            require(self.words(offset, 8).tolist() == [e] * 8, "peer epoch mismatch")
        for offset in (layout.DirectPushCountDoneOffset(r, e & 1, 0), layout.DirectPushPlanReadyOffset(r, e & 1, 0)):
            require(self.words(offset, 8).tolist() == [(e + 1) // 2 * 8] * 8, "peer plan mismatch")
        for layer in layers:
            exact(run, layer, "physical loads", layer.placement.physical_load[0], layer.route.sends * repeats)
            layer.placement.physical_load.zero_()
        last = layers[-1]
        sent = run.mod._send_counts(last.layer, run.device, run.n)[:, e & 1]
        exact(run, last, "physical sends", sent, last.route.sends)
        dist.barrier()


def exact(run, layer, name, actual, expected, *, start=0):
    """Compare values, or byte views for storage checks, with the first mismatch in launch coordinates."""
    import torch
    if torch.equal(actual, expected):
        return
    where = (f"{name} rank={run.rank} layer={layer.i} requested={run.arm} selected={run.mode} "
             f"route={run.route} live={run.live} rows={run.n}")
    require(actual.shape == expected.shape, f"{where} actual={tuple(actual.shape)} expected={tuple(expected.shape)}")
    offset = (actual != expected).byte().flatten().argmax().item()
    index = []
    for size in reversed(actual.shape):
        offset, pos = divmod(offset, size)
        index.insert(0, pos)
    got, want = actual[tuple(index)].item(), expected[tuple(index)].item()
    index[0] += start
    raise ValueError(f"EXPERIMENT {where} index={tuple(index)} actual={got} expected={want}")


def check_rows(run, layer, slots, routed):
    import torch
    # The hash maps every row of the predetermined valid IDs. Check slots
    # before using them as indices, even on rows excluded from dispatch.
    exact(run, layer, "physical slots", slots, layer.route.slots)
    logical = layer.placement.physical_to_logical_map[0][slots.long()]
    exact(run, layer, "logical ids", logical, layer.route.ids)
    filler = routed[run.live:].view(torch.uint8)
    if torch.count_nonzero(filler):
        exact(run, layer, "routed filler bytes", filler, torch.zeros_like(filler), start=run.live)


def details(run, layer, values, x, residual, added, mixed, consumed):
    import torch
    import torch.distributed as dist
    progress, live = run.progress, run.live
    slots, routed = layer.moe.experts.slot_ids, values["routed"]
    sent = layer.route.sends.clone()
    dist.all_reduce(sent)
    received = run.mod._joint_received(progress.raw, progress.layout, progress.slot, sent.view(8, 52)[run.rank])
    wire = progress.wire[:live, :, :5280 if run.n >= 4096 else 10240]
    down = values.get("down")
    require(not run.n or down is not None, "missing rounded down projection")
    check_rows(run, layer, slots, routed)

    def check_bf16(name, actual, target):
        if run.residual:
            exact(run, layer, name + " bytes", actual.view(torch.uint8), target.view(torch.uint8))
        else:
            exact(run, layer, name, actual, target)

    check_bf16("ordered sum", routed[:live], ordered_sum(run.mod, wire, run.n >= 4096))
    if run.n:
        check_bf16("BF16 add", added, routed + down)
    tensors = dict(input=(x, residual, layer.route.ids, layer.route.weights), slots=(slots,), sends=(layer.route.sends,),
                   incoming=received[:2], intermediate=received[2:], wire=(wire,), routed=(routed,),
                   codec=values.get("codec", ()), down=() if down is None else (down,),
                   add=(added,), post=(mixed,), next=(consumed,))
    if "mixes" in values:
        tensors.update({key: values[key] for key in PROJECTION_FIELDS})
    return {key: [v.contiguous().clone() for v in ts] for key, ts in tensors.items()}


def residual_step(run, layer, residual, x, mixes, project, mark, launch, snapshot, values):
    result = layer.decoder._forward_ffn(x, None, layer.context, defer_reduce=False, staging=None,
                                        allow_local_post=layer.i not in STOPS)
    split = isinstance(result, tuple)
    a, b = result if split else (result, None)
    if launch is not None:
        require(split == (layer.i in launch["readers"]) and split == (b is not None), "wrong local split")
        if split:
            require(a is values["routed"] and b is values["down"], "reader replaced local terms")
    if mark:
        mark("terms", layer.i)
    if not run.n:
        if mark:
            mark("post", layer.i)
            mark("next", layer.i)
        return a, residual, residual[:, 0, :], (), (), ()
    pre, post, comb = mixes
    pending = run.model.V41HCPost(a, post, comb, None, b)
    check = (run.mod._residual_dispatch(launch["posts"][run.case["layers"].index(layer.i)], pending, probe=snapshot)
             if launch is not None else nullcontext())
    with check as rounded:
        mixed, y, next_mixes, quant = run.mod._residual_post(
            run.model, pending, residual, pre, layer.join, layer.norm, boundary=layer.i in STOPS,
            final=layer.i == 39, config=run.ckpt.config)
    if mark:
        mark("post", layer.i)
    qkv = ()
    if quant is not None and project:
        if launch is None:
            projected = layer.attn._project_qkv(y, quant)
        else:
            linear = layer.attn.wq_a_wkv
            original = linear.forward
            used = []

            def checked(codes, **kw):
                require(codes is quant.codes and kw["block_scale"] is quant.scales, "QKV replaced the FP8 input")
                used.append(True)
                return original(codes, **kw)

            with patch.object(linear, "forward", checked):
                projected = layer.attn._project_qkv(y, quant)
            require(used == [True] and projected.shape == (run.n, 1792) and projected.dtype == y.dtype,
                    "wrong QKV projection")
        qkv = (projected,)
    if mark:
        mark("next", layer.i)
    return rounded if split else a, mixed, y, next_mixes, (() if quant is None else (quant.codes, quant.scales)), qkv


def step(run, layer, residual, x, consume, mark=None, launch=None, snapshot=False, values=None):
    if mark:
        mark("begin", layer.i)
    mixes = None
    if run.n:
        c = run.ckpt.config
        mixes = pre, post, comb = run.model.v41_hc_mixes(residual, *layer.hc, c["rms_norm_eps"], c["hc_eps"],
                                                  c["hc_sinkhorn_iters"])
    if mark:
        mark("experts", layer.i)
    if run.residual:
        return residual_step(run, layer, residual, x, mixes, consume, mark, launch, snapshot, values)
    added, _ = layer.moe._forward_normal(
        x, None, run.total, run.maximum, False, None, None, min_num_tokens_per_gpu=run.minimum)
    if mark:
        mark("add", layer.i)
    mixed = run.model.v41_hc_post(added, residual, post, comb) if run.n else residual
    if mark:
        mark("post", layer.i)
    following = run.model._v41_hc_input(mixed, pre, layer.norm) if consume and run.n else None
    if consume and not run.n:
        following = mixed[:, 0, :]
    if mark and consume:
        mark("next", layer.i)
    return added, mixed, following


def chain(run, end, launch=None, mark=None, snapshots=None, reference=None):
    import torch
    import torch.distributed as dist
    residual, x = run.inputs
    outputs = []
    reader = getattr(run, "residual", False)
    for layer in run.layers:
        consume = end != "post" or layer is not run.layers[-1]
        if reader:
            consume = end == "next"
        if launch is None:
            added, mixed, following, *extra = step(run, layer, residual, x, consume)
        else:
            if snapshots is not None and reference:
                old = reference[layer.i]["wire"][0]
                torch.bitwise_not(old, out=run.progress.wire[:len(old), :, :old.size(-1)])
                dist.barrier()
            with observe(run, layer, launch, snapshots is not None, mark) as values:
                added, mixed, following, *extra = step(run, layer, residual, x, consume, mark, launch,
                                                        snapshots is not None, values)
                if reader:
                    values["mixes"], values["quantized"], values["qkv"] = extra
                    require(bool(extra[2]) == (consume and layer.i in launch["qkv"]), "missing QKV")
            if snapshots is not None:
                run.progress.check(launch, [layer], 1)
                data = details(run, layer, values, x, residual, added, mixed, following)
                if reference:
                    for key in data:
                        check_bytes(run, data[key], reference[layer.i][key], key, layer)
                else:
                    snapshots[layer.i] = data
                dist.barrier()
            if run.kind == "decode":
                outputs.append(values["routed"])
                if reader:
                    outputs.append(values["down"])
        if reader:
            outputs.extend((mixed, following, *extra[0], *extra[1], *extra[2]))
        else:
            outputs.extend((added, mixed))
            if consume:
                outputs.append(following)
        residual, x = mixed, following
    return outputs


@contextmanager
def arm_scope(run, arm):
    import torch
    import torch.distributed as dist
    torch.cuda.synchronize()
    dist.barrier()
    shared = [layer.moe.shared_experts for layer in run.layers]
    v4 = run.rt.v4
    if run.residual:
        launch = residual_launch(run.kind, arm, run.case, run.rank)
        scope = run.model.petit_residual_experiment() if arm == "reader" else nullcontext()
    else:
        scope = (v4.joint_decode_experiment(arm, run.n, shared) if run.kind == "decode" else
                 v4.joint_prompt_experiment(arm, run.workspace.config, run.n, run.minimum, max(run.counts),
                                            shared, common=False))
        launch = expected(run.kind, arm, run.n, max(run.counts))
    with scope as mode, ExitStack() as stack:
        if run.residual:
            mode = launch["mode"]
        require(mode == launch["mode"], f"rank={run.rank} requested={arm} selected={mode} "
                f"expected={launch['mode']} live={run.live} rows={run.n}")
        run.arm, run.mode, run.route = arm, mode, launch["route"]
        for layer in run.layers:
            stack.enter_context(layer.placement.load_rows.local_replay(run.n, run.live))
        pair = run.mod.petit.gluon_petit_live_requests(run.device)
        try:
            pair[0].fill_(run.live if run.n else 1)
            pair[1].fill_(run.n or 1)
            torch.cuda.synchronize()
            dist.barrier()
            yield launch
        finally:
            torch.cuda.synchronize()
            pair.fill_(1)


def capture(run, launch, end, markers=None, *, wire=None):
    import torch
    import torch.distributed as dist
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    dist.barrier()
    if markers:
        markers.capture_begin(graph)
    with torch.cuda.graph(graph):
        outputs = chain(run, end, launch, markers.mark if markers else None)
    if markers:
        markers.capture_end(graph, bs=run.n)
    for value in outputs:
        if run.residual:
            value.view(torch.uint8).fill_(255)
        else:
            value.fill_(float("nan"))
    if wire is not None:
        actual = run.progress.wire[:len(wire), :, :wire.size(-1)]
        torch.bitwise_not(wire, out=actual)
    if run.residual:
        torch.cuda.synchronize()
        dist.barrier()
        if run.rank == _RESIDUAL["delay_rank"]:
            time.sleep(_RESIDUAL["delay_ms"] / 1000)
    graph.replay()
    run.progress.check(launch, run.layers, 1)
    if wire is not None:
        exact(run, run.layers[-1], "replay wire", actual, wire)
    return graph, outputs


def check_inputs(run):
    actual = [*run.inputs, *(t for l in run.layers for t in (l.route.ids, l.route.weights))]
    run.pl.common_equal(actual, run.frozen, "joint input drift")


def check_bytes(run, outputs, want, where, layer=None):
    import torch
    try:
        run.pl.common_equal(outputs, want, where if layer is None else f"{layer.i} {where}")
    except ValueError:
        if run.kind != "decode":
            raise
        for i, (got, ref) in enumerate(zip(outputs, want)):
            if layer is None and getattr(run, "residual", False):
                owner, name = run.layers[0], f"chain output {i}"
            elif layer is None:
                keys = OUTPUTS["decode"]
                owner, name = run.layers[i // len(keys)], keys[i % len(keys)]
            else:
                owner, name = layer, str(i)
            if got.dtype == ref.dtype:
                exact(run, owner, f"{where} {name} bytes", got.view(torch.uint8), ref.view(torch.uint8))
        raise


def check_call(run, launch, outputs, repeats, want):
    run.progress.check(launch, run.layers, repeats)
    check_bytes(run, outputs, want, "joint chain")
    check_inputs(run)


def residual_outputs(reference, *, decode):
    import torch
    want = {}
    for end in _RESIDUAL["ends"]:
        keys = ("routed", "down") if decode else ()
        keys += ("post", "next", "mixes", "quantized") + (("qkv",) if end == "next" else ())
        want[end] = [t for s in reference.values() for key in keys for t in s[key]]
    require(all(torch.isfinite(t.float()).all() for t in want["next"]), "nonfinite residual reference")
    return want


def qualify(run):
    import torch
    reference, graphs, arms = {}, {}, {}
    variants, ends = comparison_axes(run.kind, run.residual)
    for index, arm in enumerate(variants):
        with arm_scope(run, arm) as launch:
            # Only this eager invocation requests a diagnostic down or rounded sum store.
            chain(run, "next", launch, snapshots={} if index else reference,
                  reference=reference if index else None)
            if not index and run.residual:
                run.want = residual_outputs(reference, decode=run.kind == "decode")
            elif not index:
                outputs = [t for s in reference.values() for key in OUTPUTS[run.kind] for t in s[key]]
                require(all(t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in outputs),
                        "nonfinite or non-BF16 reference")
                run.want = dict(next=outputs, post=outputs[:-1])
            check_inputs(run)
            for end in ends:
                eager = chain(run, end, launch)
                check_call(run, launch, eager, 1, run.want[end])
                wire = reference[run.layers[-1].i]["wire"][0] if run.residual else None
                graph, replay = capture(run, launch, end, wire=wire)
                check_bytes(run, replay, run.want[end], f"joint {arm} {end} replay")
                check_inputs(run)
                if run.kind == "decode":
                    graphs[arm, end] = graph, replay
            arms[arm] = dict(eager=launch, capture=launch, exact=True, replay=True, progress=True)
    hashes = {key: run.pl.output_digest(t for layer in reference.values() for t in layer[key])
              for key in (RESIDUAL_FIELDS if run.residual else FIELDS)}
    evidence = dict(rank=run.rank, arms=arms, sha256=hashes, sends=[l.route.sends.tolist() for l in run.layers])
    return graphs, run.pl.common_gather(evidence)


def diagnose(run, launch):
    import torch
    import torch.distributed as dist
    graph = None
    if run.kind == "decode":
        markers = run.pl.load_step_timing(str(Path(run.args.out).parent))
        graph, outputs = capture(run, launch, "next", markers)
        check_bytes(run, outputs, run.want["next"], "marked graph")
        seq = markers.RECORDS[-1]
        require(not seq["dropped"], "dropped marks")
    else:
        marks = run.pl.EagerMarks()
    anchor = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    dist.barrier()
    before = time.monotonic_ns()
    anchor.record()
    anchor.synchronize()
    after = time.monotonic_ns()
    if graph is not None:
        token = markers.before_replay(graph)
        graph.replay()
        markers.after_replay(token)
        run.pl.harvest_sampled(markers)
        names = seq["names"]
        origin = anchor.elapsed_time(token[1])
        offsets = [origin + t for t in markers.RECORDS[-1]["t"]]
    else:
        outputs = chain(run, "next", launch, marks.mark)
        names = marks.names
        torch.cuda.synchronize()
        offsets = [anchor.elapsed_time(ev) for ev in marks.events]
    finish = time.monotonic_ns()
    check_call(run, launch, outputs, 1, run.want["next"])
    require(len(set(names)) == len(names), "duplicate marks")
    return dict(before_ns=before, after_ns=after, finished_ns=finish, device_ms=dict(zip(names, offsets, strict=True)))


def measure(run, graphs, arm, end):
    import torch.distributed as dist
    with arm_scope(run, arm) as launch:
        target = "next" if end == "diagnostic" else end
        calls = _FIXED["calls"][run.kind]
        want = run.want[target] * calls
        if run.kind == "decode":
            graph, outputs = graphs[arm, target]
            invoke = graph.replay
        else:
            def invoke():
                nonlocal outputs
                outputs = [v for _ in range(calls) for v in chain(run, target)]

        for _ in range(_FIXED["warmup"]):
            invoke()
        check_call(run, launch, outputs, _FIXED["warmup"] * calls, want)
        start = time.time_ns()
        if end == "diagnostic":
            sample = diagnose(run, launch)
        else:
            sample = run.pl.dist_timing.time_calls(invoke, _FIXED["iters"], barrier=dist.barrier)
        stop = time.time_ns()
        if end != "diagnostic":
            check_call(run, launch, outputs, _FIXED["iters"] * calls, want)
            sample = [v / calls for v in sample]
        return dict(start_utc_ns=start, end_utc_ns=stop, exact=True, progress=True,
                    per_rank=run.pl.common_gather(sample))


def run_case(run, layers, data, index, case, baseline):
    import torch
    r = run.rank
    run.case = case
    run.layers = [layers[i] for i in case["layers"]]
    run.n, run.live, run.counts = case["rows"][r], case["live"][r], case["counts"]
    run.total, run.maximum = sum(run.counts), max(run.counts)
    run.minimum = min(run.counts) if run.counts == case["rows"] else None
    for layer in run.layers:
        if run.residual:
            layer.context = run.mod._residual_context(
                run.model, run.counts, run.n, decode=run.kind == "decode", decoder=layer.i >= 20,
                mixed=not case["case"].startswith("equal"))
        exclude = None
        if case["case"] == "idle":
            exclude = run.pl.common_excluded("idle", dict(a=layer.row, b=shifted(layer.row)))
        layer.route = draw(run.pl, run.rt, data, layer, r, run.n, run.live, run.kind, run.device, exclude)
    with run.ckpt.tensors() as get:
        embedding = get("embed.weight")
        indices = (torch.arange(run.n) + r * 32768) % len(embedding)
        x = embedding[indices].to(run.device)
    run.inputs = x[:, None].repeat(1, 4, 1), x
    run.frozen = [v.clone() for v in (*run.inputs, *(t for l in run.layers for t in (l.route.ids, l.route.weights)))]
    graphs, checks = qualify(run)
    validate_checks(run.pl, run.kind, case, checks, residual=run.residual)
    if baseline is not None:
        require(checks == baseline["checks"], f"{case['case']} precheck drift before measurement")
    blocks = []
    for rep, end, arm in schedule(run.kind, run.args.phase, index, residual=run.residual):
        blocks.append(dict(rep=rep, end=end, arm=arm, **measure(run, graphs, arm, end)))
    run.want = None
    return dict(**case, checks=checks, blocks=blocks)


def device_run(pl, args):
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    require(dist.get_world_size() == 8 and dist.get_rank() == rank, "expected local EP8")
    from tokenspeed.runtime.models import deepseek_v41 as model
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, joint_decode, joint_prompt, mm

    root = Path(args.ts_src).resolve()
    mod, info = pl.load_test(root)
    rt = mod._rebalance_runtime()
    module = mod._petit_launch_module()
    providers = (mod, module, model, rt.v4, mod.petit, mm, decode, joint_decode, joint_prompt)
    residual = args.residual is not None
    kind = args.residual or args.joint
    if residual:
        from tokenspeed_kernel.ops import residual as joins
        from tokenspeed_kernel_amd.ops.gfx950 import mhc
        providers += (joins, mhc)
    require(all(Path(inspect.getfile(m)).resolve().is_relative_to(root) for m in providers),
            "wrong TokenSpeed provider")
    require(module.kFusedPromptForced is None and module.kCommonPrompt is False
            and pl.petit_switches() == _FIXED["switches"] and pl.shared_expert_preshuffle_mode() != "all",
            "require local defaults and canonical shared weights")
    ckpt = Checkpoint(pl, args.checkpoint, args.placement)
    data = counts(pl, args.counts)
    record = dict(experiment=RESIDUAL if residual else "EXPERIMENT joint", phase=args.phase, kind=kind,
                  settings=experiment_settings(residual),
                  toolkit=pl.dist_timing.git_head(pl.HERE), tokenspeed=pl.dist_timing.git_head(root),
                  test=info["sha256"], runtime=pl.dist_timing.runtime_versions(), results=[])
    check = args.residual_check or args.joint_check
    baseline = json.loads(Path(check).read_text()) if check else None
    if baseline is not None:
        validate(pl, baseline, "check")
    header(record, args.phase, baseline)
    run = SimpleNamespace(pl=pl, mod=mod, rt=rt, model=model, ckpt=ckpt, kind=kind, args=args, residual=residual,
                          rank=rank, device=device, module=module)
    stream = torch.cuda.Stream(device)
    with torch.no_grad():
        sequence = list(cases(pl, kind, residual=residual))
        layers = {}
        for i in sorted({i for case in sequence for i in case["layers"]}):
            if rank == 0:
                print(f"{record['experiment']} {kind} checkpoint layer {i}", flush=True)
            layers[i] = build_layer(pl, mod, rt, ckpt, i, rank, device, stream, model=model if residual else None)
        profile = next(iter(layers.values())).layer._moe_backend_state.profile
        run.workspace = mod.petit._get_workspace(device, profile)
        cfg = run.workspace.config
        require((cfg.max_tokens_per_rank, cfg.logical_inter_dim, cfg.route_i8_round_rows()) == (32768, 2304, 4096)
                and not module.MegaMoEShareInput(cfg._solution_id), "wrong workspace or protocol")
        run.progress = Progress(run)
        for index, case in enumerate(sequence):
            if case["moved"] and not sequence[index - 1]["moved"]:
                move(rt, layers.values(), rank)
            if rank == 0:
                print(f"{record['experiment']} {kind} {args.phase} {case['case']} moved={case['moved']}", flush=True)
            prior = baseline["results"][index] if baseline else None
            record["results"].append(run_case(run, layers, data, index, case, prior))
        validate(pl, record, args.phase, baseline)
        if rank == 0:
            Path(args.out).write_text(json.dumps(record, allow_nan=False))
        dist.barrier()
    os._exit(0)


def header(record, phase, baseline):
    wanted = experiment_settings(record["experiment"] == RESIDUAL)
    require(record["experiment"] in (RESIDUAL, "EXPERIMENT joint") and record["phase"] == phase and record["kind"] in ARMS
            and record["settings"] == wanted and re.fullmatch("[0-9a-f]{64}", record["test"]), "wrong header")
    require((phase == "check") == (baseline is None), "missing or unexpected precheck")
    for key in ("tokenspeed", "toolkit"):
        require(record[key]["dirty_paths"] == 0 and re.fullmatch("[0-9a-f]{40}", record[key]["commit"]),
                f"dirty or missing {key}")
    runtime = record["runtime"]
    require(runtime["torch"] and runtime["hip"] and len(runtime["devices"]) == 8
            and all(d.split(":")[0] == "gfx950" for d in runtime["devices"]), "wrong runtime")
    if baseline is not None:
        for key in ("experiment", "kind", "toolkit", "tokenspeed", "test", "runtime"):
            require(record[key] == baseline[key], f"precheck {key} drift")


def validate_checks(pl, kind, case, checks, *, residual=False):
    import struct
    require(len(checks) == 8, "missing rank")
    variants, _ = comparison_axes(kind, residual)
    for rank, check in enumerate(checks):
        n = case["rows"][rank]
        require(check["rank"] == rank and set(check["arms"]) == set(variants), "missing arm or wrong rank")
        for arm, actual in check["arms"].items():
            launch = (residual_launch(kind, arm, case, rank) if residual else
                      expected(kind, arm, n, max(case["counts"])))
            require(actual["eager"] == actual["capture"] == launch and actual["exact"] is True
                    and actual["progress"] is True and actual["replay"] is True, f"rank {rank} {arm} check failed")
        hashes = check["sha256"]
        require(pl.exact_digests(hashes, RESIDUAL_FIELDS if residual else FIELDS), "missing exact evidence")
        require(len(check["sends"]) == len(case["layers"]) and all(len(row) == 416 for row in check["sends"]),
                "missing layer sends")
        digest = hashlib.sha256()
        for sends in check["sends"]:
            digest.update(struct.pack("<416i", *sends))
        require(digest.hexdigest() == hashes["sends"], "wrong send digest")
    for j in range(len(case["layers"])):
        pl.common_load([dict(sends=c["sends"][j]) for c in checks], case["live"])


def check_marks(record, launch, layers):
    require(0 < record["before_ns"] <= record["after_ns"] <= record["finished_ns"], "wrong diagnostic brackets")
    sample = record["device_ms"]
    names = set()
    previous = 0
    for i in layers:
        main = ["begin", "experts"]
        for kernel, _ in launch["launches"]:
            if kernel[0].isupper():
                main.extend([kernel + ".start", kernel + ".end"])
        main.extend(["routed", "join", "terms" if "posts" in launch else "add", "post", "next"])
        paths = [main]
        if launch["shared"] != "idle":
            paths.append(["routed" if launch["shared"] == "main" else "experts",
                          "gate.start", "gate.end", "down.start", "down.end", "shared", "join"])
        for path in paths:
            times = [sample[f"{i}:{k}"] for k in path]
            require(all(type(x) in (float, int) and math.isfinite(x) and x >= previous for x in times)
                    and times == sorted(times), "invalid diagnostic timeline")
            names.update(f"{i}:{k}" for k in path)
        previous = sample[f"{i}:next"]
    require(set(sample) == names and previous > 0, "missing or extra marks")


def validate(pl, record, phase, baseline=None):
    header(record, phase, baseline)
    kind = record["kind"]
    originals = {}
    residual = record["experiment"] == RESIDUAL
    sequence = cases(pl, kind, residual=residual)
    for index, (case, result) in enumerate(zip(sequence, record["results"], strict=True)):
        require(all(result[k] == v for k, v in case.items()), "missing or reordered case")
        checks = result["checks"]
        validate_checks(pl, kind, case, checks, residual=residual)
        if baseline:
            require(checks == baseline["results"][index]["checks"], "checks drifted")
        if case["moved"]:
            changed = False
            for old, new in zip(originals[case["case"]], checks, strict=True):
                keys = ("input", "wire", "routed", "codec", "down", "add", "post", "next")
                for key in keys + (PROJECTION_FIELDS if residual else ()):
                    require(old["sha256"][key] == new["sha256"][key], f"move changed {key}")
                changed |= old["sha256"]["slots"] != new["sha256"]["slots"]
            require(changed, "no physical change after move")
        else:
            originals[case["case"]] = checks
        for block, wanted in zip(result["blocks"], schedule(kind, phase, index, residual=residual), strict=True):
            require((block["rep"], block["end"], block["arm"]) == wanted, "wrong block order")
            require(block["exact"] is True and block["progress"] is True and len(block["per_rank"]) == 8
                    and 0 < block["start_utc_ns"] < block["end_utc_ns"], "bad block")
            for rank, sample in enumerate(block["per_rank"]):
                if phase == "diagnostic":
                    check_marks(sample, checks[rank]["arms"][block["arm"]]["capture"], case["layers"])
                else:
                    require(isinstance(sample, list) and pl.valid_times(sample, _FIXED["iters"]), "bad unmarked timing")


def read(pl, paths, *, residual=False):
    import statistics
    require(1 <= len(paths) <= 3, "expected CHECK [TIMED [DIAGNOSTIC]]")
    experiment_inputs()
    records = []
    for phase, path in zip(PHASES, paths):
        record = json.loads(Path(path).read_text())
        require(record["experiment"] == (RESIDUAL if residual else "EXPERIMENT joint"), "wrong experiment")
        validate(pl, record, phase, records[0] if records else None)
        records.append(record)
    kind = records[0]["kind"]
    variants, _ = comparison_axes(kind, residual)
    label = dict(experiment=records[0]["experiment"], kind=kind)
    print(json.dumps(dict(**label, phases=list(PHASES[:len(records)]), cases=len(record["results"]), exact=True)))
    for record in records[1:]:
        for result in record["results"]:
            key = dict(**label, case=result["case"], moved=result["moved"])
            times = {}
            for block in result["blocks"]:
                if record["phase"] == "diagnostic":
                    print(json.dumps(dict(**key, **block)))
                    continue
                stats = pl.dist_timing.reduce_repetition(block["per_rank"])
                times.setdefault((block["end"], block["arm"]), []).append(stats["max_over_ranks_median_ms"])
            for (end, arm), rows in times.items():
                base = times[end, variants[0]]
                comparison = pl.compare_repetitions(rows, base)
                threshold = 2 * max(statistics.stdev(a) / statistics.mean(a) for a in (rows, base))
                resolved = comparison["verdict"] != "overlap" and abs(comparison["ratio"] - 1) > threshold
                print(json.dumps(dict(**key, end=end, arm=arm, repetition_ms=rows, vs_control=comparison,
                                      twice_relative_sd=threshold, resolved=resolved)))


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--joint", choices=ARMS)
    group.add_argument("--residual", choices=ARMS)
    ap.add_argument("--residual-check")
    ap.add_argument("--phase", choices=PHASES, required=True)
    ap.add_argument("--joint-check")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--counts", nargs="+", required=True)
    ap.add_argument("--ts-src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", choices=["32768"], required=True, help="bench-lease placeholder")
    ap.add_argument("--count-layer", choices=["9"], required=True, help="bench-lease placeholder")
    args = ap.parse_args(argv)
    check, wrong = ((args.residual_check, args.joint_check) if args.residual else
                    (args.joint_check, args.residual_check))
    if wrong is not None or bool(check) != (args.phase != "check"):
        ap.error("supply the matching experiment check only for timed and diagnostic phases")
    return args


def main(pl, argv):
    if argv[0] in ("--read-joint", "--read-residual"):
        read(pl, argv[1:], residual=argv[0] == "--read-residual")
    elif argv[0] == "--joint-export":
        data = counts(pl, argv[1:])
        print(json.dumps(dict(experiment="EXPERIMENT joint", kinds=["decode", "prefill"], counts=data.tolist()),
                         separators=(",", ":")))
    else:
        args = parse(argv)
        experiment_inputs()
        require(pl.petit_switches() == _FIXED["switches"], "wrong Petit switches")
        device_run(pl, args)
    return 0
