#!/bin/bash
# post.sh TOOLKIT JOB_RUN_DIR OUT_JSON [HOST_MEM ...]: the admission verdicts and the device-memory and KFD-eviction
# timeline of one manage_server.py run (a DEP8 TokenSpeed hour on MI355X: the defaults below are that device's). It
# prints each admission window's serving/gpu_admission.py verdict (the load window and each measured client's), then
# runs the toolkit's profiling/gpu_activity.py over those windows' samples, one window per admission window plus
# "job" from the first start to the last end, with --vram-timeline 5 --eviction-timeline 60 --vram-full-gib 287.48
# (POST_VRAM_FULL_GIB) and, per HOST_MEM file (board/gpu-job.sh's lease-status-during.txt), --host-mem; its report
# goes to OUT_JSON and OUT_JSON minus .json plus .txt. Last, per window: the device VRAM peak per GPU, the minimum
# free (POST_DEVICE_GIB 287.98 minus the peak) and the KFD eviction seconds per GPU.
# POST_ACTIVITY_ARGS: more gpu_activity.py options, split on spaces (e.g. "--own-kfd all" for a server whose DRM VRAM
# exceeds the device, an Iris heap, where the default match finds no own KFD process and every eviction reads 0).
set -euo pipefail
[ "$#" -ge 3 ] || { sed -n '2,10p' "$0" >&2; exit 2; }
TK=$1 R=$2 OUT=$3; shift 3
HM=(); for h in "$@"; do HM+=(--host-mem "$h"); done
read -r -a XA <<< "${POST_ACTIVITY_ARGS:-}"
S=(); W=(); first=; last=
for v in "$R"/load-window/verdict.json "$R"/measure/*/admission/verdict.json; do
  [ -f "$v" ] || continue
  d=$(dirname "$v"); name=$(basename "$d"); [ "$name" = admission ] && name=$(basename "$(dirname "$d")")
  read -r s e adm viol < <(python3 -c 'import json,sys; v=json.load(open(sys.argv[1])); w=v["window"]; print(w["start_utc"], w["end_utc"], v["admissible"], len(v.get("violations") or []))' "$v")
  echo "verdict $name $s $e admissible=$adm violations=$viol"
  smp=$d/samples.jsonl; [ -f "$smp" ] || smp=$d/samples.jsonl.gz
  S+=(--samples "$smp"); W+=(--window "$name=$s,$e")
  [ -n "$first" ] || first=$s; last=$e
done
[ -n "$first" ] || { echo "no admission window in $R"; exit 1; }
python3 "$TK/profiling/gpu_activity.py" "${S[@]}" "${W[@]}" --window "job=$first,$last" --vram-timeline 5 \
  --eviction-timeline 60 --vram-full-gib "${POST_VRAM_FULL_GIB:-287.48}" "${HM[@]}" "${XA[@]}" --out-json "$OUT" > "${OUT%.json}.txt" 2>&1
python3 - "$OUT" "${POST_DEVICE_GIB:-287.98}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); total = float(sys.argv[2])
for w in d["windows"]:
    vram = w.get("vram") or {}
    gpus = sorted(vram, key=int)
    ev = ((w.get("evictions") or {}).get("summary") or {}).get("ms_by_class") or {}
    peak = [vram[g]["max_gib"] for g in gpus]
    evs = [sum(ev.get(g, {}).values()) / 1000 for g in gpus]
    print(f"window {w.get('label')} {w.get('start_utc')} {w.get('end_utc')}")
    print("  vram peak GiB per GPU: " + " ".join(f"{p:.1f}" for p in peak) +
          (f" [{min(peak):.1f}, {max(peak):.1f}]" if peak else ""))
    print(f"  min free GiB ({total} - peak): " + " ".join(f"{total - p:.1f}" for p in peak) +
          (f" [{total - max(peak):.1f}, {total - min(peak):.1f}]" if peak else ""))
    print("  KFD evicted s per GPU: " + " ".join(f"{e:.1f}" for e in evs) + (f" (sum {sum(evs):.1f})" if evs else ""))
PY
