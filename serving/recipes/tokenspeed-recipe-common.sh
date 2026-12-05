# shellcheck shell=bash
# The --print-argv record of the TokenSpeed recipes written as one `ts serve` command
# (recipes/glm-5.3-flash, muse-spark-open and kimi-k3 tokenspeed-*.sh). Sourced by such a recipe
# with its arguments, right after `set -euo pipefail`:
#   source "$(dirname "${BASH_SOURCE[0]}")/../tokenspeed-recipe-common.sh" "$@"
# The recipe then states the variables it needs to start with recipe_require (skipped under
# --print-argv), exports HIP_VISIBLE_DEVICES="${GPU_IDS}" only to start
# ([[ "${RECIPE_PRINT}" == 1 ]] || export ...; appctl.py requires that text), names a RECIPE_*
# variant it reads with recipe_variant, and starts the server with `recipe_exec serve ARG...` in
# place of `exec "${TS_BIN}" serve ARG...`.
#
# RECIPE_PRINT_ARGV=1 or the argument --print-argv: print one JSON line on stdout and exit 0
# without starting anything, in the schema of the DeepSeek V4.1 Flash recipes'
# (recipes/deepseek-v4.1-flash/tokenspeed-dspark5-common.sh recipe_json):
#   {"schema_version":1,"layout":...,"variant":{...},"variant_id":...,"recipe":...,
#    "recipe_sha256":...,"common":...,"common_sha256":...,"env":{...},
#    "rejected_at_e8fd096e":null,"argv":[...]}
# layout is the recipe file name without its tokenspeed-<method>- prefix (tokenspeed-mtp4-tp8ep8.sh
# -> tp8ep8); variant reads the argv (kv_cache_dtype, prefill_chunk, max_num_seqs,
# data_parallel_size, max_num_seqs_per_rank) plus every recipe_variant; env holds
# HIP_VISIBLE_DEVICES (GPU_IDS, null when unset) and, with --moe-backend gluon_petit, the fixed
# TOKENSPEED_JIT_COMPILE_CHECK=off those recipes export. manage_server.py run --config reads the
# record (variant.data_parallel_size is the attention-DP size of the KV capacity check).
# On start the same line is written to stderr (the server log) as "recipe-resolved <json>".
#
# Gluon Petit fusion switches (the part below the source check, shared with the DeepSeek V4.1 Flash
# recipes): a Petit recipe defines RECIPE_PETIT_FUSED_SET (and RECIPE_PETIT_REFUSED) and calls
# `recipe_petit_switches BACKEND` before recipe_exec. The resolved switches are exported on start
# (RECIPE_SERVER_ENV, after RECIPE_UNSET_ENV is unset) and recorded in env after
# TOKENSPEED_JIT_COMPILE_CHECK, and, when not at their defaults, as variant petit_fusion and
# petit_* keys (variant_id ,petit_fusion=fused,petit_<switch>=<value>...), as the DeepSeek records
# name them. A recipe that does not call it records and exports nothing more.
#
# Petit variants with a model's values as inputs: `recipe_petit_prefill_chunk DEFAULT BOUND WHY`
# (RECIPE_PREFILL_CHUNK up to Petit's per-rank capacity; its check recipe_prefill_chunk_refusal is in
# the part shared with the DeepSeek V4.1 Flash recipes) and `recipe_petit_shared_expert_aux_stream`
# (RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM).

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "tokenspeed-recipe-common.sh is sourced by a TokenSpeed recipe; run the recipe" >&2
  exit 2
fi

# Gluon Petit fusion switches, shared by every TokenSpeed Petit recipe (moved here from
# recipes/deepseek-v4.1-flash/tokenspeed-dspark5-common.sh, which sources this file with
# --petit-switches for this part only). Each switch is a server-environment variant: an opt-in
# TokenSpeed variable read once at import, off by default, refused unless the recipe's --moe-backend
# is gluon_petit; off leaves it out of the server environment (the recipe unsets
# RECIPE_PETIT_UNSET_ENV before it starts, so the server never inherits one from the caller).
#   RECIPE_PETIT_FUSE_PREP off | on -> TOKENSPEED_PETIT_FUSE_PREP=1 (C1)
#   RECIPE_PETIT_STAGE1_N128 off | on -> TOKENSPEED_PETIT_STAGE1_N128=1 (C5)
#   RECIPE_PETIT_STAGE1_N128_SELECT rows (default) | experts -> TOKENSPEED_PETIT_STAGE1_N128_SELECT=experts
#                          (C5's selector; needs RECIPE_PETIT_STAGE1_N128=on)
#   RECIPE_PETIT_STAGE2_N128 off | on -> TOKENSPEED_PETIT_STAGE2_N128=1 (C5b)
#   RECIPE_PETIT_FUSE_POST off | on -> TOKENSPEED_PETIT_FUSE_POST=1 (C3)
#   RECIPE_PETIT_FUSION    none (default) | fused -> fused turns on every switch of the model's
#                          RECIPE_PETIT_FUSED_SET; a switch of the set given explicitly with another
#                          value is refused.
# A model recipe defines, before it calls recipe_apply_petit_switches:
#   RECIPE_PETIT_FUSED_SET=(SUFFIX=VALUE ...)  its fused set (the one place to change it)
#   RECIPE_PETIT_REFUSED=("SUFFIX:REASON" ...) optional: switches the model cannot use; any value
#                          other than the switch's off word is refused with REASON
# and recipe_die MESSAGE (print and exit 2). The DeepSeek V4.1 Flash recipes and the recipes that
# source this file whole (recipe_petit_switches below) define it.

# Recipe variable suffix -> TokenSpeed variable, its 'on' value and the
# variable's off/default word; in export order. TOKENSPEED_PETIT_STAGE1_N128_MAX_ROWS is no variant
# but changes C5's row rule, so it is unset too (the server never inherits an unrecorded bound).
RECIPE_PETIT_SWITCHES=(
  FUSE_PREP:TOKENSPEED_PETIT_FUSE_PREP:1:off:on
  STAGE1_N128:TOKENSPEED_PETIT_STAGE1_N128:1:off:on
  STAGE1_N128_SELECT:TOKENSPEED_PETIT_STAGE1_N128_SELECT:experts:rows:experts
  STAGE2_N128:TOKENSPEED_PETIT_STAGE2_N128:1:off:on
  FUSE_POST:TOKENSPEED_PETIT_FUSE_POST:1:off:on
)
# Petit switches (per-hop trace, C6, C7) with no code in the TokenSpeed these recipes serve: refused
# when set, so a recipe never claims a variant the server ignores.
RECIPE_PETIT_UNPORTED=(TRACE DROP_ADMIT COMBINE_NOBARRIER)
# The TokenSpeed variables a Petit recipe unsets before it exports its resolved switches.
RECIPE_PETIT_UNSET_ENV=(
  TOKENSPEED_PETIT_FUSE_PREP TOKENSPEED_PETIT_STAGE1_N128 TOKENSPEED_PETIT_STAGE1_N128_SELECT
  TOKENSPEED_PETIT_STAGE2_N128 TOKENSPEED_PETIT_FUSE_POST TOKENSPEED_PETIT_TRACE
  TOKENSPEED_PETIT_DROP_ADMIT TOKENSPEED_PETIT_COMBINE_NOBARRIER TOKENSPEED_PETIT_STAGE1_N128_MAX_ROWS
)
RECIPE_PETIT_REFUSED=()

# recipe_apply_petit_switches BACKEND: append the fusion switches to RECIPE_SERVER_ENV and record
# the resolved ones (suffix=value, each not at its default) in RECIPE_VARIANT_PETIT.
recipe_apply_petit_switches() {
  local backend="$1" fusion="${RECIPE_PETIT_FUSION:-none}" entry suffix name on off_word on_word
  local value from_set item lower refused
  declare -A want=()
  for suffix in "${RECIPE_PETIT_UNPORTED[@]}"; do
    local unported="RECIPE_PETIT_${suffix}"
    [[ -z "${!unported:-}" ]] ||
      recipe_die "${unported}=${!unported}: TOKENSPEED_PETIT_${suffix} is not ported to this TokenSpeed branch, so the server would ignore it"
  done
  case "${fusion}" in
    none) ;;
    fused)
      for item in "${RECIPE_PETIT_FUSED_SET[@]}"; do
        [[ " ${RECIPE_PETIT_SWITCHES[*]} " == *" ${item%%=*}:"* ]] ||
          recipe_die "RECIPE_PETIT_FUSED_SET: ${item%%=*} is not a switch of RECIPE_PETIT_SWITCHES"
        want[${item%%=*}]="${item#*=}"
      done
      ;;
    *) recipe_die "RECIPE_PETIT_FUSION=${fusion}: expected none or fused" ;;
  esac
  if [[ "${fusion}" != none && "${backend}" != gluon_petit ]]; then
    recipe_die "RECIPE_PETIT_FUSION=${fusion}: only the Gluon Petit MoE backend reads the Petit fusion switches; this recipe uses --moe-backend ${backend:-?}"
  fi
  RECIPE_VARIANT_PETIT=()
  for entry in "${RECIPE_PETIT_SWITCHES[@]}"; do
    IFS=: read -r suffix name on off_word on_word <<<"${entry}"
    local var="RECIPE_PETIT_${suffix}"
    value="${!var:-}"
    from_set="${want[${suffix}]:-}"
    for refused in "${RECIPE_PETIT_REFUSED[@]}"; do
      [[ "${refused%%:*}" == "${suffix}" ]] || continue
      [[ -z "${from_set}" ]] ||
        recipe_die "RECIPE_PETIT_FUSED_SET: ${suffix} is refused by this recipe: ${refused#*:}"
      [[ -z "${value}" || "${value}" == "${off_word}" ]] ||
        recipe_die "${var}=${value}: ${refused#*:}"
    done
    if [[ -n "${from_set}" && -n "${value}" && "${value}" != "${from_set}" ]]; then
      recipe_die "${var}=${value} conflicts with RECIPE_PETIT_FUSION=${fusion}, which sets it ${from_set}"
    fi
    [[ -n "${value}" ]] || value="${from_set:-${off_word}}"
    [[ "${value}" == "${off_word}" || "${value}" == "${on_word}" ]] ||
      recipe_die "${var}=${value}: expected ${off_word} or ${on_word}"
    [[ "${value}" == "${off_word}" ]] && continue
    [[ "${backend}" == gluon_petit ]] ||
      recipe_die "${var}=${value}: only the Gluon Petit MoE backend reads ${name}; this recipe uses --moe-backend ${backend:-?}"
    RECIPE_SERVER_ENV+=("${name}=${on}")
    lower="$(tr '[:upper:]' '[:lower:]' <<<"${suffix}")"
    RECIPE_VARIANT_PETIT+=("petit_${lower}=${value}")
  done
  if [[ " ${RECIPE_VARIANT_PETIT[*]-} " == *" petit_stage1_n128_select=experts "* &&
    " ${RECIPE_VARIANT_PETIT[*]-} " != *" petit_stage1_n128=on "* ]]; then
    recipe_die "RECIPE_PETIT_STAGE1_N128_SELECT=experts needs RECIPE_PETIT_STAGE1_N128=on (TokenSpeed reads the selector only with TOKENSPEED_PETIT_STAGE1_N128=1)"
  fi
  RECIPE_VARIANT_FUSION="${fusion}"
}

# recipe_prefill_chunk_refusal CHUNK BOUND WHY: print why a resolved prefill chunk is refused, or
# nothing when it is accepted: CHUNK must be a positive integer and, when BOUND is not empty, at most
# BOUND (WHY: the model's reason, e.g. Petit's per-rank capacity at its EP size). The caller refuses
# with the text in its own form (recipe_petit_prefill_chunk below; the DeepSeek V4.1 Flash recipes'
# recipe_die).
recipe_prefill_chunk_refusal() {
  local chunk="$1" bound="$2" why="$3"
  if ! [[ "${chunk}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RECIPE_PREFILL_CHUNK=${chunk}: expected 'default' or a positive integer"
  elif [[ -n "${bound}" ]] && ((chunk > bound)); then
    echo "prefill chunk ${chunk} > ${bound}: ${why}"
  fi
}

if [[ "${1-}" == --petit-switches && $# -eq 1 ]]; then
  return 0
fi

RECIPE_SELF="$(realpath "${BASH_SOURCE[1]}")"
RECIPE_PRINT="${RECIPE_PRINT_ARGV:-0}"
if (($# > 0)); then
  if [[ "$1" != --print-argv || $# -ne 1 ]]; then
    echo "usage: $(basename "${RECIPE_SELF}") [--print-argv]" >&2
    exit 2
  fi
  RECIPE_PRINT=1
fi
RECIPE_VARIANTS=()
RECIPE_SERVER_ENV=() # NAME=VALUE pairs exported on start and recorded in env
RECIPE_UNSET_ENV=()  # variables unset on start, so the server never inherits them from the caller

# recipe_die MESSAGE: a refused variant.
recipe_die() {
  echo "$(basename "${RECIPE_SELF}"): $*" >&2
  exit 2
}

# recipe_require NAME MESSAGE: NAME must be set to start the server (not to print the record).
recipe_require() {
  [[ "${RECIPE_PRINT}" == 1 || -n "${!1:-}" ]] || {
    echo "$(basename "${RECIPE_SELF}"): $1: $2" >&2
    exit 1
  }
}

# recipe_variant NAME VALUE DEFAULT: a RECIPE_* variant the recipe resolved; named in variant, and
# in variant_id when VALUE is not DEFAULT.
recipe_variant() {
  RECIPE_VARIANTS+=("$1=$2=$3")
}

# recipe_petit_unset_switches: unset every Petit fusion variable (RECIPE_PETIT_UNSET_ENV) on start, so
# the server never inherits one from the caller. A Petit recipe without fusion switches (GLM-5.3 Flash,
# Kimi K3) calls it alone; recipe_petit_switches calls it before its resolved switches are exported.
recipe_petit_unset_switches() {
  RECIPE_UNSET_ENV+=("${RECIPE_PETIT_UNSET_ENV[@]}")
}

# recipe_petit_switches BACKEND: resolve the Petit fusion switches (recipe_apply_petit_switches with
# the recipe's RECIPE_PETIT_FUSED_SET), unset every Petit switch on start, and name the set and every
# switch not at its default as variants.
recipe_petit_switches() {
  local item
  recipe_apply_petit_switches "$1"
  recipe_petit_unset_switches
  [[ "${RECIPE_VARIANT_FUSION}" == none ]] || recipe_variant petit_fusion "${RECIPE_VARIANT_FUSION}" none
  # only switches not at their default are listed, so each is named in variant_id
  for item in "${RECIPE_VARIANT_PETIT[@]}"; do
    recipe_variant "${item%%=*}" "${item#*=}" ""
  done
}

# recipe_petit_prefill_chunk DEFAULT BOUND WHY: resolve RECIPE_PREFILL_CHUNK
#   default (DEFAULT) | positive integer N <= BOUND -> recipe_prefill_chunk=N, which the recipe passes
#   as --chunked-prefill-size N --max-prefill-tokens N; anything else is refused with
#   recipe_prefill_chunk_refusal's text (WHY: the model's reason for BOUND). The variant is named in
#   the record by the argv (variant.prefill_chunk, variant_id chunk=N).
recipe_petit_prefill_chunk() {
  local refusal
  recipe_prefill_chunk="${RECIPE_PREFILL_CHUNK:-default}"
  [[ "${recipe_prefill_chunk}" == default ]] && recipe_prefill_chunk="$1"
  refusal="$(recipe_prefill_chunk_refusal "${recipe_prefill_chunk}" "$2" "$3")"
  if [[ -n "${refusal}" ]]; then
    echo "${refusal}" >&2
    exit 2
  fi
}

# recipe_petit_shared_expert_aux_stream: resolve RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM
#   off (default) | on -> on exports TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM=1 on start (the model's
#   shared expert forks onto the auxiliary stream under graph capture with Gluon Petit); off leaves it
#   unset, so the server never inherits it. Named in the record's variant
#   (petit_shared_expert_aux_stream, in variant_id when on) and, when on, the variable in the record's
#   env (RECIPE_SERVER_ENV), as the DeepSeek V4.1 Flash recipes' variant of the same name.
recipe_petit_shared_expert_aux_stream() {
  local aux="${RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM:-off}"
  unset TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM
  case "${aux}" in
    off) ;;
    on) RECIPE_SERVER_ENV+=(TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM=1) ;;
    *)
      echo "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=${aux}: expected off or on" >&2
      exit 2
      ;;
  esac
  recipe_variant petit_shared_expert_aux_stream "${aux}" off
}

recipe_json() {
  python3 - "${RECIPE_SELF}" "${BASH_SOURCE[0]}" "${GPU_IDS-}" \
    "$(printf '%s\n' "${RECIPE_VARIANTS[@]}")" "$(printf '%s\n' "${RECIPE_SERVER_ENV[@]}")" \
    "$@" <<'PY'
import hashlib, json, os, re, sys
recipe, common, gpu_ids, variants, server_env, *argv = sys.argv[1:]
digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def value(flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default
kv = value("--kv-cache-dtype", "auto")
chunk = int(value("--chunked-prefill-size"))
seqs = int(value("--max-num-seqs"))
dp = int(value("--data-parallel-size", 1))
variant = {"kv_cache_dtype": kv, "prefill_chunk": chunk, "max_num_seqs": seqs,
           "data_parallel_size": dp, "max_num_seqs_per_rank": seqs // dp}
extra = ""
for item in variants.splitlines():
    name, val, default = item.split("=", 2)
    variant[name] = val
    if val != default:
        extra += f",{name}={val}"
env = {"HIP_VISIBLE_DEVICES": gpu_ids or None}
if value("--moe-backend") == "gluon_petit":
    env["TOKENSPEED_JIT_COMPILE_CHECK"] = "off"
env.update(item.split("=", 1) for item in server_env.splitlines() if item)
layout = re.sub(r"^tokenspeed-[^-]+-", "", os.path.basename(recipe))[: -len(".sh")]
print(json.dumps({
    "schema_version": 1,
    "layout": layout,
    "variant": variant,
    "variant_id": f"kv={kv},chunk={chunk}{extra}",
    "recipe": recipe, "recipe_sha256": digest(recipe),
    "common": os.path.abspath(common), "common_sha256": digest(common),
    "env": env,
    "rejected_at_e8fd096e": None,
    "argv": argv,
}, separators=(",", ":")))
PY
}

# recipe_exec ARG...: print the record and exit (--print-argv), or log it and exec TS_BIN ARG....
recipe_exec() {
  if [[ "${RECIPE_PRINT}" == 1 ]]; then
    recipe_json "$@"
    exit 0
  fi
  ((${#RECIPE_UNSET_ENV[@]} == 0)) || unset "${RECIPE_UNSET_ENV[@]}"
  ((${#RECIPE_SERVER_ENV[@]} == 0)) || export "${RECIPE_SERVER_ENV[@]}"
  echo "recipe-resolved $(recipe_json "$@")" >&2
  exec "${TS_BIN}" "$@"
}
