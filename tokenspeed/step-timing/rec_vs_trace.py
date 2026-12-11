#!/usr/bin/env python3
"""r11-rec's join (dsv41-mi355-c64-384 round 11): an hour's expert-load records (and `tokenspeed expert-placement --json` of them) against
r10-eplb's proxy records and r11-trace's per-layer late ranks (kernel_components.py --collective-skew --skew-json).

  rec_vs_trace.py --hour-json H.json --hour-records DIR --proxy-json P.json --proxy-records DIR --skew-json S.json
  rec_vs_trace.py --late-only --hour-records DIR --skew-json S.json [--eval-plan LABEL=PLAN.pt] (repeatable)

--late-only (r1-wait, dsv41-mi355-dep8-top3): records against another build's late ranks without the CLI's JSON or a
proxy: each layer's busiest rank and busiest/mean come from the records' rank loads under the trivial placement, and
the output gives the match counts per step type and the share of each step type's Combine peer wait that sits in the
layers whose late rank is the records' busiest rank.

Rank loads under the trivial placement (rank = physical slot // (slots / ep_size)) come from the summed records'
physical_count. Prints markdown: per layer the hour's busiest/mean and busiest rank, the plan's after and bound, the
proxy's busiest/mean and busiest rank, the Pearson r of the 8 rank loads (hour vs proxy), r11-trace's most-often-late
rank at MegaMoECombine (decode-only and prefill-carrying steps, agents mapped by the skew JSON's own "agents"), and the
match counts; then the plan's removed excess weighted by r11-trace's per-layer Combine peer wait. Torch only (CPU).
Tests: test_rec_vs_trace.py (no device).
"""
import argparse, json
from pathlib import Path
import torch


def rank_loads(directory):
    files = sorted(Path(directory).glob("*.expert-load.pt"))
    tot = None
    for f in files:
        r = torch.load(f, weights_only=True)
        p = r["physical_count"].double()
        tot = p if tot is None else tot + p
        ep = int(r["ep_size"])
    layers, slots = tot.shape
    return tot.view(layers, ep, slots // ep).sum(-1), len(files)


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--late-only", action="store_true",
                    help="only --hour-records and --skew-json: busiest rank per layer from the records against the late ranks")
    for k in ("hour-json", "hour-records", "proxy-json", "proxy-records", "skew-json"):
        ap.add_argument("--" + k, required=k in ("hour-records", "skew-json"))
    ap.add_argument("--eval-plan", action="append", default=[], metavar="LABEL=PLAN.pt",
                    help="also give each plan's busiest/mean on the hour's load (logical counts of the hour records)")
    a = ap.parse_args()
    if a.late_only:
        return late_only(a)
    if not (a.hour_json and a.proxy_json and a.proxy_records):
        ap.error("--hour-json, --proxy-json and --proxy-records are required without --late-only")
    H = json.load(open(a.hour_json))["rows"]; P = json.load(open(a.proxy_json))["rows"]
    hl, hn = rank_loads(a.hour_records); pl, pn = rank_loads(a.proxy_records)
    sk = json.load(open(a.skew_json)); agents = sk["agents"]
    late = {}; wait = {}
    for x in sk["launches"]:
        if x["collective"] != "MegaMoECombine" or x["layer"] < 0:
            continue
        late[(x["step_type"], x["layer"])] = (agents[x["most_often_late"]], x["most_often_late_share"])
        wait[(x["step_type"], x["layer"])] = x["peer_wait_min_duration_us"]
    print(f"records: hour {hn}, proxy {pn}; agents -> DP ranks {agents}")
    print("| layer | hour before | hour busiest rank | plan after | bound | proxy before | proxy busiest rank | r(hour, proxy rank loads) "
          "| trace late rank, decode (share) | trace late rank, Mix (share) | Combine peer wait us decode / Mix |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    m = dict(dec=0, mix=0, proxy=0, pdec=0, pmix=0, dec_strong=0, n_dec_strong=0, mix_strong=0, n_mix_strong=0)
    rs = []
    for h, p in zip(H, P):
        l = h["layer"]; r = pearson(hl[l], pl[l]); rs.append(r)
        d = late.get(("decode-only", l)); x = late.get(("prefill-carrying", l))
        hb = h["busiest_before"]; pb = p["busiest_before"]
        m["dec"] += d is not None and d[0] == hb; m["mix"] += x is not None and x[0] == hb; m["proxy"] += hb == pb
        m["pdec"] += d is not None and d[0] == pb; m["pmix"] += x is not None and x[0] == pb
        if d and d[1] >= 0.9: m["n_dec_strong"] += 1; m["dec_strong"] += d[0] == hb
        if x and x[1] >= 0.9: m["n_mix_strong"] += 1; m["mix_strong"] += x[0] == hb
        print(f"| {l} | {h['before']:.4f} | {hb} | {h['after']:.4f} | {h['bound']:.4f} | {p['before']:.4f} | {pb} | {r:+.3f} "
              f"| {d[0]} ({d[1]:.2f}) | {x[0]} ({x[1]:.2f}) | {wait[('decode-only', l)]:.1f} / {wait[('prefill-carrying', l)]:.1f} |")
    n = len(H)
    print(f"\nhour busiest rank = trace late rank: decode {m['dec']}/{n} (where the late share >= 0.9: {m['dec_strong']}/{m['n_dec_strong']}), "
          f"Mix {m['mix']}/{n} (share >= 0.9: {m['mix_strong']}/{m['n_mix_strong']})")
    print(f"proxy busiest rank = trace late rank: decode {m['pdec']}/{n}, Mix {m['pmix']}/{n}")
    print(f"hour busiest rank = proxy busiest rank: {m['proxy']}/{n}; r(hour, proxy) per layer: median {sorted(rs)[n // 2]:+.3f}, "
          f"min {min(rs):+.3f}, max {max(rs):+.3f}")
    for st in ("decode-only", "prefill-carrying"):
        w = [wait[(st, h["layer"])] for h in H]
        rem = [(h["before"] - h["after"]) / (h["before"] - 1) if h["before"] > 1 else 0.0 for h in H]
        R = sum(wi * ri for wi, ri in zip(w, rem)) / sum(w)
        print(f"plan's removed excess weighted by r11-trace's {st} Combine peer wait per layer: {R:.4f} "
              f"(unweighted mean of per-layer removed shares {sum(rem) / n:.4f})")
    eval_plans(a.hour_records, a.eval_plan)


def skew_late(path):
    sk = json.load(open(path)); agents = sk["agents"]
    late = {}; wait = {}
    for x in sk["launches"]:
        if x["collective"] != "MegaMoECombine" or x["layer"] < 0:
            continue
        late[(x["step_type"], x["layer"])] = (agents[x["most_often_late"]], x["most_often_late_share"])
        wait[(x["step_type"], x["layer"])] = x["peer_wait_min_duration_us"]
    return agents, late, wait


def late_only(a):
    hl, hn = rank_loads(a.hour_records)
    agents, late, wait = skew_late(a.skew_json)
    ratio = hl.max(-1).values / hl.mean(-1)
    busiest = hl.argmax(-1)
    print(f"records: {hn}; agents -> DP ranks {agents}")
    print("| layer | records busiest/mean | records busiest rank | late rank, decode (share) | late rank, Mix (share) "
          "| Combine peer wait us decode / Mix |")
    print("|---|---|---|---|---|---|")
    st = ("decode-only", "prefill-carrying")
    m = {s: [0, 0, 0.0, 0.0, 0, 0] for s in st}  # match, layers, matched wait, all wait, strong match, strong layers
    for l in range(hl.shape[0]):
        b = int(busiest[l]); cells = []
        for s in st:
            d = late.get((s, l))
            if d is None:
                cells.append("-"); continue
            w = wait[(s, l)]; ok = d[0] == b
            m[s][0] += ok; m[s][1] += 1; m[s][2] += w if ok else 0.0; m[s][3] += w
            if d[1] >= 0.9:
                m[s][5] += 1; m[s][4] += ok
            cells.append(f"{d[0]} ({d[1]:.2f}){' =' if ok else ''}")
        print(f"| {l} | {float(ratio[l]):.4f} | {b} | {cells[0]} | {cells[1]} | "
              f"{wait.get((st[0], l), 0.0):.1f} / {wait.get((st[1], l), 0.0):.1f} |")
    print(f"\nrecords busiest/mean, mean over {hl.shape[0]} layers: {float(ratio.mean()):.4f} (max {float(ratio.max()):.4f})")
    for s in st:
        k, n, mw, aw, ks, ns = m[s]
        print(f"{s}: records' busiest rank = late rank in {k}/{n} layers (late share >= 0.9: {ks}/{ns}); "
              f"those layers hold {mw / aw if aw else 0.0:.4f} of the Combine peer wait")
    eval_plans(a.hour_records, a.eval_plan)


def eval_plans(directory, plans):
    files = sorted(Path(directory).glob("*.expert-load.pt"))
    logical = sum(torch.load(f, weights_only=True)["logical_count"].double() for f in files)
    ep = int(torch.load(files[0], weights_only=True)["ep_size"])
    for item in plans:
        label, path = item.split("=", 1)
        m = torch.load(path, weights_only=True)["physical_to_logical_map"].long()
        loads = logical.gather(1, m).view(m.shape[0], ep, -1).sum(-1)
        ratio = loads.max(-1).values / loads.mean(-1)
        print(f"plan {label} on the hour's load: busiest/mean mean over {m.shape[0]} layers {float(ratio.mean()):.4f}, "
              f"max {float(ratio.max()):.4f}; per layer " + " ".join(f"{float(x):.3f}" for x in ratio))


if __name__ == "__main__":
    main()
