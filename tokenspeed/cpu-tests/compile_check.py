#!/usr/bin/env python3
"""Compile TokenSpeed kernels (the MoE kernels and the gfx950 MXFP8 GEMMs) for gfx950 with no GPU (no
device opened, nothing launched), compare two AMDGCN listings' instruction streams, and print one listing's
resources and instruction mix per source region.

  compile_check.py compile --ts-src TREE --kernel KERNEL [--profile dsv41_flash|dsv41_flash_dspark|dsv41_flash_r32|gpt_oss_120b|dsv4|kimi_k3|muse_spark]
                           [--asm-out FILE]   (dsv41_flash_r32: the 416-slot replicated geometry, --ep 8, where
                                              the tree registers it)
                           [--ep 4|8] [--capacity N]   (Petit kernels only)
                           [--stage1-tile m32|m64w4|m64w8]   (stage1, stage1_n128, stage1_bf16, stage1_fused,
                                                              stage1_fused_combine)
                           [--pipelined-dispatch]   (the stage1 kernels: Kernels(pipelined_dispatch=True) of
                                                 TOKENSPEED_PETIT_PIPELINED_DISPATCH, where the tree has it)
                           [--compute-inter N]   (the stage1 and stage2 kernels: Kernels(compute_inter=N) of
                                                 TOKENSPEED_PETIT_LOGICAL_INTER, where the tree has it)
                           [--finish-combine]   (stage1_fused_combine: Kernels(finish_combine=True) of
                                                 TOKENSPEED_PETIT_FUSED_COMBINE=2, where the tree has it)
                           [--zero-filler]   (combine and stage1_fused_combine: Kernels(zero_filler=True) of
                                              TOKENSPEED_PETIT_COMBINE_ZERO_FILLER, where the tree has it)
                           [--share-w2]   (stage1_fused and stage1_fused_combine at --stage1-tile m64w8:
                                           Kernels(share_w2=True) of TOKENSPEED_PETIT_STAGE2_SHARE_W2, where the
                                           tree has it)
                           [--lists-ahead]   (the stage1 kernels with --pipelined-dispatch: Kernels(lists_ahead=True)
                                              of TOKENSPEED_PETIT_PUSH_LISTS_AHEAD, where the tree has it)
                           [--combine-reducers R]   (stage1_fused_combine with --finish-combine:
                                                     Kernels(combine_reducers=R) of
                                                     TOKENSPEED_PETIT_COMBINE_REDUCERS, where the tree has it)
                           [--weight-policy]   (stage1_fused and stage1_fused_combine: Kernels(weight_policy=True) of
                                                TOKENSPEED_PETIT_WEIGHT_POLICY, where the tree has it)
                           [--stage2-quad]   (with --share-w2: Kernels(share_w2_quad=True) of
                                              TOKENSPEED_PETIT_STAGE2_QUAD, only on a tree that has it; a tree
                                              without it is refused)
                           [--share-w13]   (stage1_fused and stage1_fused_combine at --stage1-tile m64w8:
                                            Kernels(share_w13=True) of TOKENSPEED_PETIT_STAGE1_SHARE_W13, only on a
                                            tree that has it; a tree without it is refused)
                           [--mnk M,N,K [--config C]]   (--mnk and --config: mxfp8_decode, mxfp8_large and
                                                         mxfp8_grouped only)
                           [--fp32-scales]   (mxfp8_large without --config: the FP32 block-scale contract)
                           [--groups G] [--quant-out]   (mxfp8_grouped only)
                           [--b-preshuffled]   (mxfp8_decode, mxfp8_large and mxfp8_grouped: B as the (16, 16)-
                                               preshuffled weight, b_preshuffled=True, only on a tree whose
                                               launchers take it; TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B=0 in the
                                               environment keeps the decode kernel's B in LDS; mxfp8_decode on
                                               TokenSpeed main's decode._launch (#4688, its B_preshuffled
                                               argument): main's preshuffled weight, B straight to registers)
                           [--shuffled-scales]   (mxfp8_large: the weight scales in main's #4563 shuffled order,
                                               shuffled_B_scales, as main's served call passes them; a tree whose
                                               launcher lacks it is refused)
                           [--rows R] [--heads H] [--no-rope] [--swa-only] [--waves [--persistent | --fp8]]
                           [--query-rope] [--kv-e4m3] [--out-group32 (with --waves and --fp8 or --kv-e4m3)]
                           (dsv41_selected only)
                           [--rows R] [--heads H] [--width W] [--kv-rows N] [--kv-fp8 [--qo-rope] [--out-group32]]
                           (dsv41_dense_prefill only)
                           [--routing bias|hash] [--splits S] [--route-remap R]
                           (sqrt_softplus_topk and gluon_sqrt_softplus_topk only; --splits on the Triton top-k: a
                           tree whose launcher takes partials)
                           [--rows R] [--config BLOCK_M,BLOCK_N,BLOCK_K,K_ITERS[,WAVES[,XCD_SLABS]]]
                           (router_splitk_gemm only)
                           --rows R [--ep 4|8] [--capacity N] [--input-bf16] [--asm-dir DIR]   (petit_launch only:
                                                the call of R rows a rank; --input-bf16 the BF16 rows Stage1
                                                quantizes itself; --asm-dir: every launch's listing, DIR/<launch>.s)
                           [--force-decode-mode MODE=ROWS ...]   (petit_launch only: the tree's kDecodeModesForced
                                                hook, DECODE_MODES_FORCED_RULE)
                           [--rows R] [--consumer attention|ffn]   (the mhc_* kernels only)
                           [--rows R] [--width W] [--index-topk K] [--index-candidates] [--index-no-limits]
                           [--index-path auto|radix|two-pass]   (dsv41_index_select only; --rows: dsv41_index_qpack too)
  compile_check.py route --ts-src TREE --shape NAME=N,K [--shape ...] [--rows LO-HI] [--json] [--b-preshuffled]
                         [--configs] [--outside MODULE:TABLE [--spans]]
  compile_check.py compare A.s B.s
  compile_check.py compare-dirs OLD_DIR NEW_DIR
  compile_check.py petit-matrix --out DIR --side LABEL TREE [VAR=VALUE ...] [--side ...] --pair A:B[@LO-HI] [--pair ...]
                                (--case PROFILE,EP,ROWS ... | --cases FILE) [--capacity 32768] [--jobs N] [--reuse]
                                [--drop-caches]   (run it under board/no-gpu/no-gpu-run: its compiles inherit it)
  compile_check.py facts LISTING.s [--region NAME=FILE_REGEX ...] [--inherit FILE_REGEX] [--loops] [--phases] [--json]
  compile_check.py flydsl-meta ARTIFACT.pkl ... [--json]   (the resources of FlyDSL kernels aiter JIT-compiled: the
                                                kernel metadata in each cached CompiledArtifact's IR, no GPU, no
                                                FlyDSL import)

compile: a stub Triton driver answers JITFunction.run's target queries (hip / gfx950 / wave 64) and the kernel's
warmup() compiles one specialization; prints compile time, VGPRs, LDS bytes and the instruction count, and
writes the AMDGCN to --asm-out. KERNEL is one of
  stage1, stage2, combine      Gluon Petit's launches as MegaMoESolutionAdapter.Kernels builds them (stage 1:
                               one row, external inputs), for the workspace _megamoe_config sizes at --ep E (4 or
                               8, default 4) and per-rank capacity --capacity N tokens (default 1024); stage 1's
                               tile is --stage1-tile: m32 (default), m64w4 or m64w8 (Kernels' m64 and w8, the
                               64-row tile with 4 or 8 warps). On a tree from TokenSpeed #5023 on (1c3bf6495, the
                               jit takes SOLUTION_ID) these and the stage1_*/stage2_*/combine_* kernels below pass
                               the named constexprs and the stages' LDS request as Invoke does (info line:
                               constexprs=, lds=), and Kernels parameters without a default that no switch sets
                               (the decode modes' fuse_stage2, ...) off (PETIT_NAMED_CONSTEXPR_RULE)
  stage1_n128, stage2_n128     Petit's 32x128 stage-1 / stage-2 tiles (Kernels(n128=True) of
                               TOKENSPEED_PETIT_STAGE1_N128, Kernels(stage2_n128=True) of TOKENSPEED_PETIT_STAGE2_N128)
  stage1_bf16                  Petit's stage 1 whose producer blocks quantize BF16 rows (Kernels(input_bf16=True)
                               of TOKENSPEED_PETIT_FUSED_QUANT)
  stage2_m64                   Petit's stage 2 pairing an expert's adjacent 32-row blocks (Kernels(stage2_m64=True)
                               of TOKENSPEED_PETIT_STAGE2_M64)
  stage1_fused                 Petit's stage 1 running stage 2's tickets in the same launch (MegaMoEStage12,
                               Kernels(fuse_stage2=True) of TOKENSPEED_PETIT_FUSED_STAGE2), where the tree has it
  stage1_fused_combine         the same with the combine in the launch too (MegaMoEStage12Combine,
                               Kernels(fuse_stage2=True, fuse_combine=True) of TOKENSPEED_PETIT_FUSED_COMBINE=1)
  combine_residual             Petit's combine with the post add (MegaMoECombineResidual, TOKENSPEED_PETIT_FUSE_POST)
  trace_ping                   Petit's trace clock-alignment kernel (MegaMoETracePing; needs TOKENSPEED_PETIT_TRACE=1)
  replica_hash                 not Petit: the per-route hashed replica choice of redundant experts
                               (tokenspeed_kernel/ops/moe/_triton/replica_hash.py, dispatch_topk_ids_hashed) for
                               int32 top-6 ids of 582 rows and a [384, 8] replica table, where the tree has it
  eplb_routing                 not Petit: online EPLB's routing launch, MegaMoE's routing-only input staging
                               (tokenspeed_kernel/ops/moe/_deep_gemm/mega_moe_stage.py, stage_mega_moe_routing_inputs:
                               the per-row replica hash and the slot counters), as dispatch_topk_ids_eplb launches it
                               before Gluon Petit for DeepSeek V4.1 Flash: int32 top-6 ids of 582 rows (the 64-row
                               token tile), FP32 weights written back in place, a [384, 33] replica table (32 redundant
                               experts), int64 slot counters and the recording window's gate
  sqrt_softplus_topk           not Petit: the router's portable Triton top-k (tokenspeed_kernel/ops/moe/_triton/
                               sqrt_softplus_topk.py, _sqrt_softplus_topk_kernel) as triton_sqrt_softplus_topk
                               launches it for DeepSeek V4.1 Flash: FP32 logits of 582 rows x 384 experts, top-6,
                               renormalized, FP32 weights, no scores; --routing bias (default: the correction bias,
                               the served layers) or hash (the hash layers' token-id table); --route-remap R: the
                               launch with route_remap (TOKENSPEED_DSV41_ROUTER_FUSED_REMAP), the ids written as
                               expert slots in its epilogue over an R-column table (1: a static placement's map,
                               8: [384, 8] replica tables), where the tree has it (a tree without it is refused)
  gluon_sqrt_softplus_topk     not Petit: the gfx950 Gluon top-k (tokenspeed_kernel_amd/ops/gfx950/moe/
                               sqrt_softplus_topk.py) as launch_gluon_sqrt_softplus_topk_gfx950 launches it, the same
                               shape and --routing / --route-remap; --splits S: FP32 split-K logit partials
                               [S, rows, 384] as the gfx950 router GEMV hands them over (S 8 at hidden 4096), default 1
                               (plain logits, the unfused router); sqrt_softplus_topk --splits S the same partials
                               (the gfx950 split-K router GEMM's), where the tree's launcher takes them (refused
                               otherwise)
  router_splitk_gemm           not MoE: the gfx950 split-K router gate GEMM (tokenspeed_kernel_amd/ops/gfx950/moe/
                               router_gemv.py, gluon_router_splitk_gemm_gfx950) as launch_gluon_router_splitk_gemm_gfx950
                               launches it for DeepSeek V4.1 Flash's gate (BF16 x [R, 5120] by [384, 5120], FP32
                               partials) at --rows R (default 470) with its row bucket's config or --config
                               BLOCK_M,BLOCK_N,BLOCK_K,K_ITERS[,WAVES[,XCD_SLABS]], where the tree has it
  mhc_mega, mhc_shifted        Prepared gfx950 join on a 256-CU MI355X, selecting the named first launch.
                               A different dispatch is an error. The shifted finish also compiles.
  mhc_mega_reader, mhc_shifted_reader
                               Same launches with the local BF16 addend.
  mhc_mega_probe, mhc_shifted_probe
                               Reader launches with an additional diagnostic store of the rounded sum.
  mhc_post, mhc_mixes_project, mhc_mixes_reduce, mhc_apply_pre, mhc_seam, mhc_post_apply_pre, mhc_fold, mhc_input_norm,
  mhc_fold_streams, mhc_input_norm_reduce, mhc_split_weight
                               not MoE: DeepSeek V4.1's hc=4 mHC seam on gfx950 (tokenspeed_kernel_amd/ops/gfx950/
                               mhc.py) at hidden 5120, --rows R decode rows (default 450: 6 x 75), each as its
                               launcher launches it: the four kernels of the served path (launch_gluon_mhc_post_gfx950,
                               launch_gluon_mhc_mixes_gfx950's project and reduce launches, and
                               launch_gluon_mhc_apply_pre_gfx950 with the RMSNorm) and mhc_seam, the one-launch seam
                               (launch_gluon_mhc_seam_gfx950, gluon_mhc_seam_gfx950; TOKENSPEED_DSV41_FUSED_MHC_SEAM,
                               at most 1,024 rows) and mhc_post_apply_pre, post and apply-pre in one launch
                               (launch_gluon_mhc_post_apply_pre_gfx950), and mhc_fold / mhc_input_norm, the folded
                               seam's two new launches (launch_gluon_mhc_post_apply_pre_mixes_gfx950: post, the mixes'
                               projection and the collapse, then the layer input's norm; TOKENSPEED_MHC_FOLD_WARPS
                               read at import) and mhc_fold_streams, its folded launch of one warp a stream
                               (TOKENSPEED_MHC_FOLD_STREAMS=1) and mhc_input_norm_reduce, its norm and the mixes'
                               reduce in one launch (TOKENSPEED_MHC_FOLD_NORM_REDUCE=1) and mhc_split_weight, the
                               mixes weight's BF16 terms made once a weight for TOKENSPEED_MHC_FOLD_WEIGHTS_AHEAD=3
                               (the folded launch then compiles with them; each form's module switch set for the
                               compile and restored, MHC_FOLD_FORMS), where the tree has it (a tree without it, a
                               fold form on a tree without its kernel or switch, or a tree without mhc.py
                               (TREE_FILES), is refused; the fold is no TokenSpeed branch's served path). --consumer attention (default): the layer input
                               with its group-32 E4M3 / UE8M0 codes (mhc_apply_pre's and mhc_seam's quantize=True); ffn:
                               BF16 only. 20 Sinkhorn iterations, rms_eps 1e-20, hc_eps 1e-6. Prints the grid, VGPRs,
                               AGPRs, SGPRs, spills, scratch, LDS, occupancy and MFMA count
  petit_launch                 Petit's kernels as the tree's MegaMoESolutionAdapter.Invoke launches them for one
                               call of --rows R rows a rank (Invoke(params, compile_only=True), the call's own
                               solution, tiles, the tree's TOKENSPEED_PETIT_* switches as the environment sets them,
                               the profile's logical intermediate width where MegaMoEParams takes it): every
                               warmup it makes is compiled with the keywords it passes, llvm_fn_attrs included;
                               the info line names each launch with its amdgpu-lds-size request (lds=, "-" for
                               none) and its listing's .amdhsa_group_segment_fixed_size (group_segment=), and
                               launch_compile_s= each launch's warmup seconds (a Triton cache hit compiles
                               nothing); the listing written to --asm-out is the first launch's; --asm-dir DIR
                               writes every launch's listing as DIR/<launch name>.s (PETIT_LAUNCH_LISTING_RULE);
                               --force-decode-mode MODE=ROWS (repeatable) sets the tree's kDecodeModesForced[MODE]
                               before the launch objects are built (a tree without the hook refused: force
                               TOKENSPEED_PETIT_<MODE>=N there) and adds forced_decode_modes=MODE=ROWS;... to the
                               info line (DECODE_MODES_FORCED_RULE)
  a4w4_ep_finalize             not Petit: the A4W4 EP registration's ep_route_finalize kernel
                               (TOKENSPEED_A4W4_EP_FUSED_FINALIZE) at the DeepSeek V4.1 target shape, top-6, or
                               with --profile dsv41_flash_dspark the draft's top-3
  mxfp8_decode                 not MoE: the gfx950 MXFP8 decode GEMM (gemm/mxfp8/decode.py) at --mnk M,N,K, launched
                               through its own _launch with the config _choose_config picks (or --config, 8 ints
                               BLOCK_M,BLOCK_N,BLOCK_K,WARPS_M,WARPS_N,NUM_BUFFERS,SPLIT_K,NUM_XCDS); native UE8M0
                               scales; also prints the config, grid, SGPRs, spills and scratch bytes
  mxfp8_large                  not MoE: the gfx950 UE8M0 MXFP8 large-tile GEMM (gemm/mxfp8/mm.py,
                               gluon_mm_mxfp8_gfx950) at --mnk M,N,K as launch_gluon_mm_mxfp8_gfx950 launches it
                               (E4M3 operands, row-major [M, K/32] / [N, K/32] scales, BF16 out, so the async scale
                               copies wherever K is a multiple of 256), with the tile and split
                               _native_launch_config picks or --config BLOCK_M,BLOCK_N,SPLITS (installed as a one-row
                               _NATIVE_TUNED_CONFIGS override for the call, as the kernel benchmark's
                               large_tile_config does, and read at any row: where mm.py reads that table only at
                               dep8_regions.uses_tables rows, uses_tables is forced for this launch's N, K and M,
                               restored after; the launch options stay the row's own); its JIT launches become
                               warmup() and the split-K scratch a CPU stand-in (the reduce, when it splits, is
                               compiled but not reported). Prints the config, waves (WARPS_M x WARPS_N), scale mode,
                               grid, MFMA instruction and count and the same resources as dsv41_selected; a tile the
                               tree cannot compile exits 1 with the compiler's message; a compiled tile or split
                               other than --config's (the launcher chose its own) exits 2, naming both.
                               --fp32-scales: the FP32 block-scale contract instead (FP32 [M, K/128] and [N/128,
                               K/128] scales, block_size [128, 128]) with the tile, waves and split
                               _fp32_launch_config picks (no --config)
  mxfp8_grouped                not MoE: the gfx950 grouped MXFP8 GEMM of DeepSeek V4.1's wo_a (gemm/mxfp8/grouped.py,
                               TOKENSPEED_DSV41_WO_A_FP8) at --groups G (default 8) groups of --mnk M,N,K (N and K
                               per group, A token-major [M, G, K]) as grouped._launch_grouped launches it (its device
                               checks skipped: CPU tensors): up to 1,024 rows the decode kernel with GROUP_N
                               (grouped_decode_config's tile, or --config, mxfp8_decode's 8 ints), above it
                               mxfp8_large's kernel with GROUP_N; --quant-out: the group-32 E4M3 output (the decode
                               kernel's QUANT_OUT epilogue; above 1,024 rows the BF16 GEMM, the separate quantize
                               after it not compiled). A tree without grouped.py but with main's grouped quantizing
                               decode GEMM (decode.py's launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950, #4815:
                               the stacked weight always preshuffled, its output always quantized) compiles that
                               launch instead, with --quant-out, at the rows its table
                               (_choose_grouped_quant_config) keys or with --config (path=decode_quant); a tree with
                               neither is refused (TREE_FILES). Prints path=decode|large_tile|decode_quant, the
                               config, grid and the same resources as mxfp8_large
  dsv41_selected               not MoE: the gfx950 DeepSeek V4.1 selected attention (attention/dsv41/selected.py,
                               gluon_dsv41_selected_attention_gfx950) as launch_gluon_dsv41_selected_attention_gfx950
                               launches it, at --rows R (default 768: a 128-request decode graph x 6 rows) x --heads H
                               (default 64) with 128 SWA and 512 global slots a row (--swa-only: no global reader) and
                               the RoPE epilogue (64 dims; --no-rope: none); the launcher's device checks are skipped
                               (CPU tensors). Prints the grid, VGPRs, AGPRs, SGPRs, spills, scratch, LDS, occupancy
                               and the MFMA instruction count. --waves: the opt-in eight-wave DMA-ring kernel
                               (selected_waves.py, gluon_dsv41_selected_attention_waves_gfx950) the launcher runs with
                               waves=True, where the tree has it (the tool says so and exits where it does not);
                               --persistent with it: that kernel's persistent work-list mode
                               (gluon_dsv41_selected_attention_persistent_gfx950, launched with persistent=True,
                               grid 256) where the tree has it; --fp8 with it: the kernel's FP8 operand mode
                               (launched with fp8=True, where the launcher takes it); --query-rope: the launch with
                               query_cos_sin (a 64-dim forward table), the kernel rotating the query's RoPE tail in
                               its prologue (TOKENSPEED_DSV41_FUSED_ATTN_ROPE) where the tree has it; --kv-e4m3: both
                               caches of 512-byte E4M3 rows at unit scale (TOKENSPEED_DSV41_KV_E4M3=1's format), which
                               a tree with that format (selected.py's _E4M3_ROW_BYTES) reads in the eight-wave
                               kernel's FP8 mode in place whatever --waves/--fp8 say (a tree without it: the tool
                               says so and exits); on a tree whose launcher chooses the eight-wave kernel by the rows
                               alone (no waves keyword: the reworked FP8 attention), --waves passes nothing with
                               --kv-e4m3 and is refused without it. The reported kernel is the main one the launch ran: the FP8 row
                               loop (gluon_dsv41_selected_attention_loop_gfx950, TOKENSPEED_DSV41_SELECTED_FP8_LOOP=1
                               with the FP8 switch and --waves) or the work list's list kernel where the tree has
                               them, else the persistent, eight-wave or four-wave kernel
  dsv41_dense_prefill          not MoE: the gfx950 DeepSeek V4.1 dense-workspace prefill attention
                               (attention/dsv41/dense_prefill.py; in a tree before upstream #4211, 072033cca, the same
                               kernels under the legacy attention/dsv4/prefill.py and sparse_prefill.py names, as on
                               the campaign branch) as launch_gluon_dsv41_dense_prefill_gfx950 (legacy:
                               launch_gluon_dsv4_prefill_gfx950) launches it at --rows R query tokens (default 2560)
                               x --heads H (default 64) x --width W selected rows a token (default 640: 128 SWA +
                               512 top-k) over an --kv-rows N BF16 workspace
                               (default 4096; 2097152 or more, 2 GiB, takes the 64-bit row gather where the tree has
                               one): the 16-head-group kernel (gluon_dsv41_dense_prefill_gfx950), or for 64/128 heads
                               above width 128 the 64-head sparse kernel it hands off to (dense_prefill_sparse.py, its
                               K64 tile up to 256 workgroups, else K32, by the launcher's choice); CPU tensors (zero
                               pages, never touched) that the launcher's device checks see as device tensors. Prints
                               the kernel name and the same resources as dsv41_selected. --kv-fp8: an E4M3
                               workspace instead, which a tree with dense_prefill_fp8.py hands to its FP8-dot kernel
                               (gluon_dsv41_dense_prefill_fp8_kernel, or upstream #5091's
                               gluon_dsv41_dense_prefill_fp8_gfx950 through its own launcher
                               launch_gluon_dsv41_dense_prefill_fp8_gfx950; a tree without it says so and exits); with
                               --qo-rope that kernel as the fused-RoPE call launches it (positions and the query's
                               and output's 64-dim tables: the query rotated in the prologue, the output back in the
                               epilogue), where the tree has it. A launcher's zero row kept by
                               tokenspeed_kernel_amd._scratch.device_constant (main since #4986, #5091) is the
                               factory's CPU tensor here, as it is for dsv41_selected
  dsv41_codec_q_norm_swa, dsv41_codec_swa_rope_scatter  not MoE: the DeepSeek V4.1 cache codec's Triton kernels as
                               the portable ops (tokenspeed_kernel/ops/attention/dsv41/triton.py) launch them on
                               main's served path, each launch a compile and the codec's device check bypassed, CPU
                               tensors of 444 rows: the decode's fused q-latent norm and SWA insert
                               (_rmsnorm_fp8_group32_swa_insert, V4.1 SWA rows), the prefill's SWA insert
                               (_swa_rope_insert)
  dsv41_codec_pack_global, dsv41_codec_pack_swa  cache_scatter's _pack_kernel of V4.1 global / SWA rows, as above
  dsv41_codec_gather_swa, dsv41_codec_gather_global  cache_gather of V4.1 rows into BF16, as above (on CPU tensors the
                               byte-wise _gather_kernel)
  dsv41_codec_gather_global_fp8, dsv41_codec_gather_swa_f32  cache_gather into E4M3 (the FP8 prefill workspace's
                               history) and FP32, as above
  dsv41_index_select           not MoE: the gfx950 DeepSeek V4.1 indexer's row select (attention/dsv41/indexer.py)
                               as launch_gluon_dsv41_index_topk_select_gfx950 launches it: FP32 logits [--rows R
                               (default 8192), --width W (default 12288)], --index-topk K picks (default 512), live
                               widths (a full layer's call; --index-no-limits: none), --index-candidates: candidate
                               blocks (a consumer layer's call); --index-path auto (default: the tree's route), radix
                               (the one-read radix select, TOKENSPEED_DSV41_RADIX_SELECT=1) or two-pass (=0), where the
                               tree has the radix select; on a tree whose radix select serves only the two-level
                               consumer select, by rule (radix_select_kernel takes force, no TOKENSPEED_DSV41_RADIX_SELECT:
                               the reworked indexer), radix compiles _launch_radix_select(..., force=True) wherever the
                               row's keys fit (else the launcher's two-pass select, as =1 did) and two-pass and auto the
                               launcher's select (RADIX_FORCE_RULE). Prints the kernel the launch compiles (a split
                               call's chunk select), its grid and waves, the resources and its shared memory
                               (metadata.shared).
                               A launcher that sizes its split by the device's CUs (main's select_parts_gfx950,
                               _cu_count) gets MI355X's 256 (CU_COUNT) without a device
  dsv41_index_qpack            not MoE: the gfx950 indexer's query pack as an index call meets it: the folded RoPE and
                               pack (attention/dsv41/_gluon/indexer.py rope_pack_index_q, _rope_pack_index_queries)
                               where the tree has it, else the scorer's own pack (_pack_index_q,
                               _pack_index_queries_padded; main's takes zero and rope, None here: a rotated query),
                               of BF16 q [--rows R (default 8192), 32, 128]
The Petit kernels need a TokenSpeed with tokenspeed_kernel.ops.moe.gluon._megamoe_config (46671ec2c and later
on users/jerryyin/ep4-beats-tp4, with a petit_kernel first argument; upstream main from #4071, a04b9012, on,
without it; compile says so and exits when the owner test has none), the opt-in kernels the commits that add
them. TokenSpeed's switches in the environment apply as they do at import in a server. The platform is the owner fixture
`mi350_platform` of tokenspeed-kernel/test/conftest.py (evaluated from that file). Run it under
board/no-gpu/no-gpu-run when another process holds the GPUs.
route (ROUTE_RULE): which kernel TREE's gemm.mm selects for a canonical UE8M0 MXFP8 call (E4M3 [M, K] codes
with [M, K/32] scales against an E4M3 [N, K] weight with [N, K/32] scales, BF16 out) at every row M of --rows
(default 1-1024), for each --shape: the tree's own registry selection as mm makes it (its _mm_traits and
_gemm_format_signature at block_size [1, 32], then select_kernel: every registered kernel's filters and priorities,
with the platform stand-in) and, where it is the large-tile gluon_mm_mxfp8_gfx950, the tile and K splits
_native_launch_config picks. Prints one line per run of consecutive rows with the same kernel and tile: NAME N,K rows
LO-HI kernel=K tile=BMxBN splits=S[-S2] (tile and splits '-' for another kernel); --json: one JSON list of those runs
instead. Nothing is compiled or launched. E.g. the decode rows at which a change to the 256x256 tile acts. With
--b-preshuffled each weight the tree's load would preshuffle (N % 16 == 0, K % 32 == 0, a large-tile shape: what
TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1 does to every projection; the switch itself acts only at a server's weight load)
carries the preshuffled mark, so the preshuffled weight's own decode buckets count, a large-tile row the tree's
mm.psh_tile_config takes prints tile=128x256psh-gG-bB splits=1, and a marked shape's lines end ' preshuffled'.
With --configs each run also carries its config where the default prints '-': a decode-kernel row
(gluon_mm_mxfp8_decode_gfx950) the config the tree's decode._choose_config picks for it (UE8M0 scales; with
--b-preshuffled the marked weight's), as tile=dec<BLOCK_M,BLOCK_N,BLOCK_K,WARPS_M,WARPS_N,NUM_BUFFERS,SPLIT_K,NUM_XCDS>
splits=<SPLIT_K>, and a large-tile row of a tree without _native_launch_config (before TokenSpeed aa21aedf) its
MXFP8_BLOCK_M x MXFP8_BLOCK_N tile with _mxfp8_num_splits' splits, so two trees' whole selections compare line for
line. Without --configs the output is unchanged.
Each run also ends in the MXFP8 launch flags its rows launch with beside main's (LAUNCH_FLAGS_RULE): ' lds-scales'
and ' scale-chunk=C' on the decode kernel (T1c, T5a), ' desc-walk' and ' quadrant-store' on the 256x256 tile (T5b),
each only where on (--json: "launch_flags", only when not empty), so rows a region leaves to main print main's line
and a tree without them prints what it did before; rows with other flags are another run. A large-tile row (not the
preshuffled 128x256 tile) of a tree whose mm.py has _nt_store_launch_option also ends in ' nt-store' where that
function, called with the row's M, N, K and splits (NT_STORE_RULE), gives NT_STORE_ALLOWED (P2n, r3-gemm:
non-temporal output stores; its switch TOKENSPEED_DSV41_MXFP8_NT_STORE is read at import from route's environment).
With --outside MODULE:TABLE (OUTSIDE_RULE) each --shape routes only the rows of --rows that TREE's region table
TABLE (a tokenspeed_kernel.regions RegionTable, imported from MODULE of TREE) leaves to main: its outside_spans
for the key (the stand-in platform's tag, any model and layout, the shape (N, K)), each span routed on its own,
so a run never crosses a span's edge; --spans prints the spans instead (one line each: NAME N K FIRST LAST) and
routes nothing. So main, which has no such table, routed span by span at the head's --spans gives the lines the
head's --outside prints when main's path is unchanged there. A tree without tokenspeed_kernel/regions.py is
refused.
compare (generic, any two AMDGCN listings): the instruction lines of the two files (no directives, labels,
comments or debug lines), so e.g. two trees' switch-off kernels can be shown identical although their source
paths and line numbers differ; exit 0 when identical, 1 otherwise. Streams that differ only in the immediates
carrying a tl.device_assert message's source path and line (ASSERT_SITE_RULE) print
'identical=False verdict=same-but-assert-site assert_site_lines=N' (still exit 1: never identical).
compare-dirs (generic): compare for every *.s file name in two directories (e.g. two trees' CPU_TESTS_ASM_DIR, or
one switch set's subdirectory of each), recursively by relative path; prints each differing file, each
same-but-assert-site file and each file present on one side only, then one line 'compared N, identical M, differ
D, only-old O, only-new W' ('same-but-assert-site A, ' before 'differ' when A > 0, so a run without one prints
what it did before); exit 0 when both directories hold the same names and every pair is identical, 1 otherwise.
petit-matrix (PETIT_MATRIX_RULE; the off-path matrix of a Petit change, r3-p6rd's matrix.sh and matrix-read.sh
folded in): for each case (PROFILE, EP, ROWS: --case, or --cases FILE of 'PROFILE EP ROWS' lines) and each --side a
--pair names whose rows cover the case (@LO-HI: only cases of LO <= ROWS <= HI), one `compile --kernel petit_launch
--profile PROFILE --ep EP --capacity C --rows ROWS` of the side's TREE in a fresh Triton cache DIR/tc-LABEL-CASE,
with the caller's environment less every TOKENSPEED_* variable plus the side's VAR=VALUE switches (CASE is
PROFILE-epEP-ROWS; DIR/LABEL-CASE.s the first launch's listing, .info compile's line, .MegaMoEStage2.amdgcn and
.MegaMoECombine.amdgcn copied from the cache where compiled); --jobs N at once (default 1). Then one line a case:
CASE, and for each pair covering it 'B:FIRST/STAGE2/COMBINE args=same|DIFF', each part 'same' (both listings and
compare's instruction streams identical), 'absent' (neither side has it) or 'DIFF', args comparing the two .info
lines without compile_s (the launches with their LDS requests and group segments, VGPRs, instruction count).
--reuse compiles only the cases whose .info DIR lacks (so an earlier run's DIR, e.g. a kept matrix, is read as it
is); without it DIR must be absent or empty. --drop-caches removes each compile's Triton cache once its listings are
copied. Exit 0 with the lines, 1 naming each compile that failed (no lines), 2 for a usage error.
facts (generic, any AMDGCN listing with .loc lines, e.g. CPU_TESTS_ASM_DIR's): the kernel's resource metadata
(VGPRs, AGPRs, total, SGPRs, VGPR/SGPR spills, scratch bytes, LDS bytes, occupancy in waves a SIMD, code bytes)
and, for the whole kernel and each --region, the instruction mix: vector memory loads by kind and width
(buffer_load_ubyte .. dwordx4, global_load_*), the bytes a lane loads, stores, s_waitcnt (with vmcnt, with
vmcnt(0)), MFMAs (scaled and plain), loaded bytes a lane per MFMA, waterfall-wrapped loads (a load right after
s_and_saveexec: its buffer resource was not provably uniform), v_readfirstlane, VALU (v_* except MFMAs) and SALU
(s_* except s_load / s_buffer_load / s_store / s_waitcnt / s_nop) counts, SGPR-spill traffic (v_readlane /
v_writelane), AGPR copies (v_accvgpr_read / write), s_nop, and VGPR-spill traffic (scratch_ops; of them
scratch_ops_in_mfma_stream, those with an MFMA among both the 16 instructions before and the 16 after). Counts are static (instructions in the listing). An instruction belongs to the region of the latest .loc whose
source file name matches that region's regex; a .loc in a file matching --inherit (default: Triton's language
files) keeps the current region, any other file ends it. E.g. the MXFP4 expert stages of a decode monokernel:
--region ug=decode_stage1.py --region down=decode_stage2.py --inherit 'decode_common.py|standard.py'.
With --loops (LOOP_RULE) it also gives each innermost loop's mix: the instructions from a label the compiler marks
"Inner Loop Header" to the last branch back to it, with s_barrier, LDS reads by kind and the vmcnt values its waits
use beside the mix above (a K loop's VMEM, barriers and waits per iteration, e.g. a GEMM's before and after a change).
With --phases (PHASE_RULE), for a listing with one innermost loop, the same mix for the instructions before the loop
(prologue), the loop (one iteration) and after it (epilogue): where a change moved work out of a kernel's prologue or
epilogue while its loop stayed the same (e.g. the dsv41 FP8 prefill's q quantization and output store).
"""
from __future__ import annotations

import argparse
import bisect
import difflib
import hashlib
import inspect
import math
import os
import re
import sys
import time
from pathlib import Path

# the mHC seam's kernels: the served four-kernel path's and the one-launch seam's, each by its Gluon kernel name
MHC_KERNELS = {"mhc_post": "gluon_mhc_post_gfx950", "mhc_mixes_project": "gluon_mhc_mixes_project_gfx950",
               "mhc_mixes_reduce": "gluon_mhc_mixes_reduce_gfx950", "mhc_apply_pre": "gluon_mhc_apply_pre_gfx950",
               "mhc_seam": "gluon_mhc_seam_gfx950", "mhc_post_apply_pre": "gluon_mhc_post_apply_pre_gfx950",
               "mhc_fold": "gluon_mhc_post_apply_pre_mixes_gfx950", "mhc_input_norm": "gluon_mhc_input_norm_gfx950",
               "mhc_fold_streams": "gluon_mhc_post_apply_pre_mixes_streams_gfx950",
               "mhc_input_norm_reduce": "gluon_mhc_input_norm_reduce_gfx950",
               "mhc_split_weight": "gluon_mhc_mixes_split_weight_gfx950"}
MHC_PREPARED = {key + suffix: name for key, name in (
    ("mhc_mega", "gluon_mega_mhc_gfx950"), ("mhc_shifted", "gluon_mhc_shifted_post_pre_norm_gfx950"))
    for suffix in ("", "_reader", "_probe")}
MHC_KERNELS.update(MHC_PREPARED)
# the folded seam's launches (launch_gluon_mhc_post_apply_pre_mixes_gfx950, an opt-in TokenSpeed build, not on every
# tree: refused on a tree without it) and its opt-in forms: kernel -> (the module switch the form's environment
# variable sets at import, its value, what it is); a form is refused on a tree without its kernel or switch
MHC_FOLD_KERNELS = ("mhc_fold", "mhc_input_norm", "mhc_fold_streams", "mhc_input_norm_reduce", "mhc_split_weight")
MHC_FOLD_FORMS = {"mhc_fold_streams": ("_FOLD_STREAMS", True, "one warp a stream (TOKENSPEED_MHC_FOLD_STREAMS=1)"),
                  "mhc_input_norm_reduce": ("_FOLD_NORM_REDUCE", True,
                                            "norm and reduce launch (TOKENSPEED_MHC_FOLD_NORM_REDUCE=1)"),
                  "mhc_split_weight": ("_FOLD_WEIGHTS_AHEAD", 3,
                                       "weight terms (TOKENSPEED_MHC_FOLD_WEIGHTS_AHEAD=3)")}
KERNELS = ("stage1", "stage1_n128", "stage1_bf16", "stage1_fused", "stage1_fused_combine", "stage2", "stage2_n128",
           "stage2_m64", "combine", "combine_residual", "trace_ping", "a4w4_ep_finalize", "mxfp8_decode",
           "dsv41_selected", "dsv41_dense_prefill", "replica_hash", "sqrt_softplus_topk",
           "gluon_sqrt_softplus_topk", "mxfp8_large", "mxfp8_grouped", *MHC_KERNELS, "router_splitk_gemm",
           "dsv41_index_select", "dsv41_index_qpack", "eplb_routing", "petit_launch",
           *("dsv41_codec_" + name for name in ("q_norm_swa", "swa_rope_scatter", "pack_global", "pack_swa",
                                                 "gather_swa", "gather_global", "gather_global_fp8", "gather_swa_f32")))
# the kernels compiled at --mnk M,N,K with an optional --config of CONFIG_INTS[kernel] ints
CONFIG_INTS = {"mxfp8_decode": 8, "mxfp8_large": 3, "mxfp8_grouped": 8}
# the TokenSpeed source file a kernel needs, relative to --ts-src, and what it is: a tree without it is refused with
# the reason before anything of the tree is imported (so a TokenSpeed installed elsewhere on sys.path cannot stand in)
AMD_GFX950 = "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/"
TREE_FILES = {"mxfp8_decode": (AMD_GFX950 + "gemm/mxfp8/decode.py", "the gfx950 MXFP8 decode GEMM"),
              "mxfp8_large": (AMD_GFX950 + "gemm/mxfp8/mm.py", "the gfx950 MXFP8 large-tile GEMM"),
              "mxfp8_grouped": (AMD_GFX950 + "gemm/mxfp8/grouped.py", "the gfx950 grouped FP8 wo_a"),
              **{kernel: (AMD_GFX950 + "mhc.py", "DeepSeek V4.1's gfx950 mHC kernels") for kernel in MHC_KERNELS},
              "router_splitk_gemm": (AMD_GFX950 + "moe/router_gemv.py", "the gfx950 router GEMV"),
              "eplb_routing": ("tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_deep_gemm/mega_moe_stage.py",
                               "MegaMoE's input staging kernel")}
TOPK_KERNELS = ("sqrt_softplus_topk", "gluon_sqrt_softplus_topk")
# --profile: the owner test's profile constants by name (dsv41_flash_r32, the target's 416 slots with 32 redundant
# experts at EP8, where the tree registers it)
PROFILES = {"dsv41_flash": "_DSV41_FLASH_PROFILE", "dsv41_flash_dspark": "_DSV41_FLASH_DSPARK_PROFILE",
            "dsv41_flash_r32": "_DSV41_FLASH_R32_PROFILE",
            # gpt-oss-120b: the one owner profile with biases (has_bias=True), EP8 only
            "gpt_oss_120b": "_GPT_OSS_120B_PROFILE",
            # the owner test's other EP8-only profiles (test_gluon_petit_distributed.py's _PROFILES), so a listing check
            # covers every geometry a dispatch change reaches
            "dsv4": "_DSV4_PROFILE", "kimi_k3": "_KIMI_K3_PROFILE", "muse_spark": "_MUSE_SPARK_PROFILE"}
PETIT_KERNELS = KERNELS[:11]  # Gluon Petit's: built by MegaMoESolutionAdapter.Kernels for _megamoe_config's workspace
# Gluon Petit's launches as Invoke makes them (compile_kernel's petit_launch keywords: rows, input_bf16);
# MegaMoEStage1Early is the stage-1 launch with the prompt rows' early stage two (TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2,
# r3-p6f4), where the tree has it
PETIT_LAUNCH_STAGES = ("MegaMoEStage1", "MegaMoEStage1Early", "MegaMoEStage12", "MegaMoEStage12Combine",
                       "MegaMoEStage2", "MegaMoECombine")
PETIT_LAUNCH_LISTING_RULE = ("petit_launch --asm-dir DIR: each launch Invoke makes is written as DIR/<launch name>.s "
                             "(MegaMoEStage1.s, MegaMoEStage2.s, MegaMoECombine.s, ...); a name the call launches again "
                             "is numbered from its second launch on (<name>-2.s), so compare-dirs pairs two calls' "
                             "launches by name and order")
# Gluon Petit's decode-mode forcing hook (DECODE_MODES_FORCED_RULE), shared with ../petit-layer/petit_layer.py.
DECODE_MODES_FORCED = "kDecodeModesForced"
DECODE_MODES_FORCEABLE = ("fused_stage2", "logical_inter", "pipelined_dispatch", "split_hot_experts")
DECODE_MODES_FORCED_RULE = (
    "--force-decode-mode MODE=ROWS (repeatable) sets kDecodeModesForced[MODE] = ROWS on the module that defines "
    "MegaMoESolutionAdapter (Gluon Petit's lib/moe/rocm/mega_moe.py) in each process before Petit's first call and "
    "its warm-up: MODE (fused_stage2, logical_inter, pipelined_dispatch, split_hot_experts) on for calls of 1..ROWS "
    "rows a rank, 0 off; a mode not given is left to the tree's own data. A tree without the attribute (TokenSpeed "
    "ed1e16ac and earlier) is refused: there a mode is forced by TOKENSPEED_PETIT_<MODE>=N in the environment. A MODE "
    "the module's source file never names in quotes (\"MODE\" or 'MODE') is refused too: the tree reads no such key, "
    "it has no choice of that mode left to force. The forced set is recorded as 'MODE=ROWS;...' (sorted by mode, '' "
    "when none)")


def parse_forced_decode_modes(words) -> dict:
    """--force-decode-mode words (MODE=ROWS) as {MODE: ROWS} (DECODE_MODES_FORCED_RULE); ValueError for a word not
    MODE=ROWS, a MODE outside DECODE_MODES_FORCEABLE or given twice, or ROWS not a non-negative integer."""
    forced = {}
    for word in words or ():
        mode, sep, rows = str(word).partition("=")
        if not sep:
            raise ValueError(f"--force-decode-mode {word!r}: expected MODE=ROWS")
        if mode not in DECODE_MODES_FORCEABLE:
            raise ValueError(f"--force-decode-mode {word!r}: MODE is one of {', '.join(DECODE_MODES_FORCEABLE)}")
        if mode in forced:
            raise ValueError(f"--force-decode-mode {word!r}: {mode} given twice")
        if not re.fullmatch(r"[0-9]+", rows):
            raise ValueError(f"--force-decode-mode {word!r}: ROWS must be a non-negative integer (0: off)")
        forced[mode] = int(rows)
    return forced


def forced_decode_modes_label(forced) -> str:
    """The forced set as recorded: 'MODE=ROWS;...' sorted by mode, '' when none (DECODE_MODES_FORCED_RULE)."""
    return ";".join(f"{mode}={rows}" for mode, rows in sorted((forced or {}).items()))


def force_decode_modes(mod, forced: dict, tree="") -> dict:
    """Set ``forced`` ({MODE: ROWS}) on ``mod.kDecodeModesForced`` (``mod``: the module that defines
    MegaMoESolutionAdapter) and return the dict's earlier contents (for restore_decode_modes); nothing for an empty
    ``forced``. A tree whose module has no hook exits, naming ``tree``, and so does a mode its source file never names
    in quotes (DECODE_MODES_FORCED_RULE)."""
    if not forced:
        return {}
    hook = getattr(mod, DECODE_MODES_FORCED, None)
    if not isinstance(hook, dict):
        where = getattr(mod, "__file__", None) or getattr(mod, "__name__", "the Petit module")
        raise SystemExit(f"--force-decode-mode: {tree or 'this TokenSpeed tree'} has no {DECODE_MODES_FORCED} in "
                         f"{where} (a tree before the forcing hook); force its decode modes with "
                         f"TOKENSPEED_PETIT_<MODE>=N in the environment there")
    source = Path(getattr(mod, "__file__", None) or "/nonexistent")
    if source.is_file():
        text = source.read_text()
        unread = [mode for mode in forced if f'"{mode}"' not in text and f"'{mode}'" not in text]
        if unread:
            raise SystemExit(f"--force-decode-mode: {tree or 'this TokenSpeed tree'}'s {source} never names "
                             f"{', '.join(unread)}: its {DECODE_MODES_FORCED} reads no such key (the tree has no "
                             f"choice of that mode to force)")
    before = dict(hook)
    hook.update(forced)
    return before


def restore_decode_modes(mod, before: dict, forced: dict) -> None:
    """Undo force_decode_modes(mod, forced): the hook holds ``before`` again."""
    if forced:
        hook = getattr(mod, DECODE_MODES_FORCED)
        hook.clear()
        hook.update(before)
# A Petit variant's keyword to MegaMoESolutionAdapter.Kernels (each is TokenSpeed's switch of that kernel: the
# header's KERNEL list); the plain stage1, stage2 and combine take none
PETIT_VARIANTS = {"stage1_n128": {"n128": True}, "stage1_bf16": {"input_bf16": True},
                  "stage1_fused": {"fuse_stage2": True},
                  "stage1_fused_combine": {"fuse_stage2": True, "fuse_combine": True},
                  "stage2_n128": {"stage2_n128": True}, "stage2_m64": {"stage2_m64": True},
                  "combine_residual": {"add_residual": True}}
# TokenSpeed's opt-in Petit switches as MegaMoESolutionAdapter.Kernels keywords (compile_kernel's keyword arguments,
# in the order the info line lists them), each with its compile option's dest and the switch a tree without the keyword
# lacks; the COUNT_SWITCHES take a count, the others True. A tree whose Kernels lacks a given one is refused,
# combine_reducers checked last.
PETIT_SWITCHES = (("pipelined_dispatch", "pipelined_dispatch", "TOKENSPEED_PETIT_PIPELINED_DISPATCH"),
                  ("compute_inter", "compute_inter", "TOKENSPEED_PETIT_LOGICAL_INTER"),
                  ("finish_combine", "finish_combine", "TOKENSPEED_PETIT_FUSED_COMBINE=2"),
                  ("zero_filler", "zero_filler", "TOKENSPEED_PETIT_COMBINE_ZERO_FILLER"),
                  ("share_w2", "share_w2", "TOKENSPEED_PETIT_STAGE2_SHARE_W2"),
                  ("lists_ahead", "lists_ahead", "TOKENSPEED_PETIT_PUSH_LISTS_AHEAD"),
                  ("combine_reducers", "combine_reducers", "TOKENSPEED_PETIT_COMBINE_REDUCERS"),
                  ("weight_policy", "weight_policy", "TOKENSPEED_PETIT_WEIGHT_POLICY"),
                  ("share_w2_quad", "stage2_quad", "TOKENSPEED_PETIT_STAGE2_QUAD"),
                  ("share_w13", "share_w13", "TOKENSPEED_PETIT_STAGE1_SHARE_W13"))
COUNT_SWITCHES = ("compute_inter", "combine_reducers")
# dsv41_selected's launch switches (--waves, --persistent, --fp8, --query-rope, --kv-e4m3), _compile_dsv41_selected's
# keywords; with --no-rope and --swa-only the options that apply to dsv41_selected only
SELECTED_SWITCHES = ("waves", "persistent", "fp8", "query_rope", "kv_e4m3")


def instructions(asm: str) -> list[str]:
    """The instruction lines of an AMDGCN listing: no directives, labels, comments or blank lines."""
    out = []
    for line in asm.splitlines():
        line = line.split(";")[0].rstrip()
        if re.match(r"^\t[a-z_][a-z0-9_]*", line) and not line.lstrip().startswith("."):
            out.append(line.strip())
    return out


# ASSERT_SITE_RULE: Triton lowers tl.device_assert to a call of __triton_assert_fail with the message "device assertion
# failed: '<msg>', in <fn> at <path>:<line>", so the source path and line of the assert are code: the message's length
# in the call's block, and, where LLVM folds the message's bytes into its printf, 4-byte chunks of it in
# __triton_assert_fail (r3-offpath: "/b/t" against "/h/t" and "2018" against "2145" in v_mov immediates). Two listings
# whose instruction streams differ only there are the same code at another assert site, verdict
# same-but-assert-site: the streams have one length, and every differing line pair has one mnemonic and the same
# operands but integer immediates, lies on the assert path on both sides (inside __triton_assert_fail, whose
# immediates must then read as message text: printable ASCII or a newline, trailing NULs aside; or in a basic block
# that calls it, where a constant may also be moved by another ASSERT_CONSTANT_MOVES instruction) and is never counted
# identical.
ASSERT_FAIL_FUNCTION = "__triton_assert_fail"
# in a block that calls it, one constant may be written into one register by another of these (the message length
# 0x102 as v_bfrev_b32_e32 4.0 in one listing, v_mov_b32_e32 0x160 in the other)
ASSERT_CONSTANT_MOVES = {"v_mov_b32_e32", "v_bfrev_b32_e32", "s_mov_b32", "s_movk_i32", "s_brev_b32"}
_IMMEDIATE = re.compile(r"-?(?:0x[0-9a-fA-F]+|[0-9]+)")
_INLINE_FLOAT = re.compile(r"-?[0-9]+\.[0-9]+")


def _instruction_sites(asm: str) -> list[tuple[str, str | None]]:
    """instructions() with each one's assert site (ASSERT_SITE_RULE): "fail" inside __triton_assert_fail, "call" in a
    basic block (from one .LBB or function label to the next) that references it, else None."""
    functions = set(re.findall(r"^\s*\.type\s+([^,\s]+),\s*@function", asm, re.M))
    rows, block, function = [], [], None

    def close():
        calls = any(ASSERT_FAIL_FUNCTION in x for x, _ in block)
        rows.extend((x, "fail" if f == ASSERT_FAIL_FUNCTION else "call" if calls else None) for x, f in block)
        block.clear()

    for line in asm.splitlines():
        label = re.match(r"^([A-Za-z_.$][\w.$]*):", line)
        if label and (label.group(1) in functions or label.group(1).startswith(".LBB")):
            close()
            if label.group(1) in functions:
                function = label.group(1)
            continue
        code = line.split(";")[0].rstrip()
        if re.match(r"^\t[a-z_][a-z0-9_]*", code) and not code.lstrip().startswith("."):
            block.append((code.strip(), function))
    close()
    return rows


def _message_text(word: str) -> bool:
    """An integer immediate whose little-endian bytes read as assert-message text (printable ASCII or a newline)."""
    value = int(word, 0)
    if value < 0 or value >= 1 << 64:
        return False
    data = value.to_bytes(8, "little").rstrip(b"\0")
    return all(0x20 <= c < 0x7f or c == 0x0a for c in data)


def assert_site_lines(a: str, b: str) -> list[tuple[str, str]] | None:
    """The differing instruction pairs of two listings when each is an assert-site difference (ASSERT_SITE_RULE);
    None when the streams differ anywhere else (or not at all: then the list is empty)."""
    sa, sb = _instruction_sites(a), _instruction_sites(b)
    if len(sa) != len(sb):
        return None
    pairs = []
    for (x, site), (y, other) in zip(sa, sb):
        if x == y:
            continue
        if site is None or site != other:
            return None
        wx, wy = re.split(r"[\s,]+", x), re.split(r"[\s,]+", y)
        constant = lambda w: _IMMEDIATE.fullmatch(w) or _INLINE_FLOAT.fullmatch(w)  # noqa: E731
        if (site == "call" and wx[0] != wy[0] and {wx[0], wy[0]} <= ASSERT_CONSTANT_MOVES and len(wx) == len(wy) == 3
                and wx[1] == wy[1] and constant(wx[2]) and constant(wy[2])):
            pairs.append((x, y))  # one constant into one register, materialized another way (e.g. v_bfrev_b32 4.0)
            continue
        if len(wx) != len(wy) or wx[0] != wy[0]:
            return None
        for u, v in zip(wx[1:], wy[1:]):
            if u == v:
                continue
            if not (_IMMEDIATE.fullmatch(u) and _IMMEDIATE.fullmatch(v)):
                return None
            if site == "fail" and not (_message_text(u) and _message_text(v)):
                return None
        pairs.append((x, y))
    return pairs


def compare(a: str, b: str) -> dict:
    ia, ib = instructions(a), instructions(b)
    digest = lambda x: hashlib.sha256("\n".join(x).encode()).hexdigest()  # noqa: E731
    sites = None if ia == ib else assert_site_lines(a, b)
    verdict = "identical" if ia == ib else "same-but-assert-site" if sites else "differ"
    return {"identical": ia == ib, "verdict": verdict, "assert_site_lines": len(sites or ()),
            "lines": (len(ia), len(ib)), "sha256": (digest(ia), digest(ib))}


def diff_lines(a: str, b: str) -> list[str]:
    """The instruction lines by which listing b differs from listing a (compare's instruction streams, no
    directives, labels, comments or debug lines): difflib's unified hunks without context or headers, each line
    '-' (a's) or '+' (b's), in stream order; empty when the streams are identical."""
    ia, ib = instructions(a), instructions(b)
    # unified_diff's first two lines are its '--- ' / '+++ ' file header; then '@@' hunk heads and '-' / '+' lines
    hunks = list(difflib.unified_diff(ia, ib, lineterm="", n=0))[2:]
    return [line for line in hunks if line[:1] in ("-", "+")]


def compare_dirs(old: Path, new: Path) -> dict:
    """compare() over every *.s file of two directories, paired by relative path: differ and same-but-assert-site
    (ASSERT_SITE_RULE) list the pairs of each verdict apart."""
    names = lambda root: {str(p.relative_to(root)) for p in root.rglob("*.s") if p.is_file()}  # noqa: E731
    a, b = names(old), names(new)
    verdicts = {n: compare((old / n).read_text(), (new / n).read_text())["verdict"] for n in a & b}
    return {"compared": len(a & b), "differ": sorted(n for n, v in verdicts.items() if v == "differ"),
            "assert_site": sorted(n for n, v in verdicts.items() if v == "same-but-assert-site"),
            "only_old": sorted(a - b), "only_new": sorted(b - a)}


PETIT_MATRIX_RULE = (
    "petit-matrix (r3-tk1, folding r3-p6rd's matrix.sh / matrix-read.sh into compile_check): each case PROFILE, EP, "
    "ROWS is compiled by `compile --kernel petit_launch --profile PROFILE --ep EP --capacity C --rows ROWS` once for "
    "each side a pair covering the case names, in a fresh Triton cache, the environment the caller's less every "
    "TOKENSPEED_* variable plus the side's switches; each pair A:B then compares B against A on the case: the first "
    "launch's listing, MegaMoEStage2's and MegaMoECombine's (the first of each name in the side's cache, by sorted "
    "path), each 'same' when both exist and their instruction streams are identical (compare's identical; a "
    "same-but-assert-site pair is DIFF), 'absent' when neither exists, else 'DIFF'; and args, compile's info line "
    "less compile_s, 'same' or 'DIFF'")
PETIT_MATRIX_PARTS = ("s", "MegaMoEStage2.amdgcn", "MegaMoECombine.amdgcn")


def _matrix_case(case) -> str:
    profile, ep, rows = case
    return f"{profile}-ep{ep}-{rows}"


def _matrix_compile(tree: str, switches: list[str], case, capacity: int, out: Path, label: str) -> tuple[int, str]:
    """One PETIT_MATRIX_RULE compile as a child process of this file: (exit status, its stderr's last lines). Writes
    out/LABEL-CASE.s and .info and copies the stage-two and combine listings from its fresh cache."""
    import shutil
    import subprocess

    profile, ep, rows = case
    name = f"{label}-{_matrix_case(case)}"
    cache = out / f"tc-{name}"
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TOKENSPEED_")}
    env.update(dict(sw.split("=", 1) for sw in switches))
    env.update(PYTHONDONTWRITEBYTECODE="1", TRITON_CACHE_DIR=str(cache))
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "compile", "--ts-src", tree, "--kernel",
                           "petit_launch", "--profile", profile, "--ep", str(ep), "--capacity", str(capacity),
                           "--rows", str(rows), "--asm-out", str(out / f"{name}.s")],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0 or not done.stdout.strip():
        return done.returncode or 1, "\n".join(done.stderr.strip().splitlines()[-3:])
    (out / f"{name}.info").write_text(done.stdout.strip().splitlines()[-1] + "\n")
    for part in PETIT_MATRIX_PARTS[1:]:
        found = sorted(p for p in cache.rglob(part) if p.is_file())
        if found:
            shutil.copyfile(found[0], out / f"{name}.{part}")
    return 0, ""


def petit_matrix_lines(out: Path, pairs, cases) -> list[str]:
    """PETIT_MATRIX_RULE's comparison over DIR's files: one line a case, each pair (a, b, lo, hi) covering it whose B
    side has an .info."""
    def part(a: Path, b: Path) -> str:
        if not a.exists() and not b.exists():
            return "absent"
        if a.exists() and b.exists() and compare(a.read_text(), b.read_text())["identical"]:
            return "same"
        return "DIFF"

    def info(path: Path):
        return re.sub(r" compile_s=[0-9.]+", "", path.read_text()) if path.exists() else None

    lines = []
    for case in cases:
        c = _matrix_case(case)
        line = c
        for a, b, lo, hi in pairs:
            if not lo <= case[2] <= hi or not (out / f"{b}-{c}.info").exists():
                continue
            v = "/".join(part(out / f"{a}-{c}.{p}", out / f"{b}-{c}.{p}") for p in PETIT_MATRIX_PARTS)
            same = info(out / f"{a}-{c}.info") == info(out / f"{b}-{c}.info")
            line += f" {b}:{v} args={'same' if same else 'DIFF'}"
        lines.append(line)
    return lines


def petit_matrix(out: Path, sides: dict, pairs, cases, capacity: int = 32768, jobs: int = 1, reuse: bool = False,
                 drop_caches: bool = False, compile_one=None) -> tuple[list[str], list[str]]:
    """PETIT_MATRIX_RULE: sides {label: (tree, [VAR=VALUE])}, pairs [(a, b, lo, hi)], cases [(profile, ep, rows)].
    Runs the compiles (compile_one(tree, switches, case, capacity, out, label) -> (status, error), _matrix_compile by
    default) and returns (lines, failures); lines are empty when a compile failed."""
    import concurrent.futures
    import shutil

    compile_one = compile_one or _matrix_compile
    todo = []
    for case in cases:
        for label in dict.fromkeys(x for a, b, lo, hi in pairs if lo <= case[2] <= hi for x in (a, b)):
            if reuse and (out / f"{label}-{_matrix_case(case)}.info").exists():
                continue
            todo.append((label, case))
    out.mkdir(parents=True, exist_ok=True)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(compile_one, sides[label][0], sides[label][1], case, capacity, out, label):
                   (label, case) for label, case in todo}
        for future in concurrent.futures.as_completed(futures):
            label, case = futures[future]
            status, error = future.result()
            if status != 0:
                failures.append(f"{label}-{_matrix_case(case)} exit {status}: {error}")
            if drop_caches:
                shutil.rmtree(out / f"tc-{label}-{_matrix_case(case)}", ignore_errors=True)
    if failures:
        return [], sorted(failures)
    return petit_matrix_lines(out, pairs, cases), []


# What compile needs from TokenSpeed beyond upstream main: tokenspeed_kernel.ops.moe.gluon._megamoe_config,
# which the owner test re-exports (added by TokenSpeed 46671ec2c, "Size Gluon Petit's per-rank token
# capacity from the server", on branch users/jerryyin/ep4-beats-tp4 of jerryyin/tokenspeed).
NEEDS_TOKENSPEED = ("a TokenSpeed whose tokenspeed_kernel.ops.moe.gluon has _megamoe_config (46671ec2c and later on "
                    "users/jerryyin/ep4-beats-tp4; upstream main from #4071, a04b9012, on)")


def require_megamoe_config(test_module) -> None:
    """Exit naming the TokenSpeed this tool needs when the owner test has no _megamoe_config."""
    if not hasattr(test_module, "_megamoe_config"):
        raise SystemExit(f"compile_check.py compile needs {NEEDS_TOKENSPEED}; "
                         f"{test_module.__file__} imports none")


def megamoe_config(t, pk, prof, ep: int, capacity: int):
    """The owner test's _megamoe_config at EP `ep` and per-rank capacity `capacity`: TokenSpeed 46671ec2c's
    (petit_kernel, profile, ep, capacity) form, or upstream main's (profile, ep, capacity) from #4071 on."""
    if "petit_kernel" in inspect.signature(t._megamoe_config).parameters:
        return t._megamoe_config(pk, prof, ep, capacity)
    return t._megamoe_config(prof, ep, capacity)


STAGE1_TILES = {"m32": (False, False), "m64w4": (True, False), "m64w8": (True, True)}


def _load_tree(ts_src: Path) -> None:
    """TREE's Python roots first on sys.path, the stub Triton driver and the owner fixture's gfx950 platform."""
    for sub in ("tokenspeed-kernel/python", "tokenspeed-kernel-amd/python", "python", "tokenspeed-kernel/test",
                "tokenspeed-kernel/test/amd/ops/moe"):
        sys.path.insert(0, str(ts_src / sub))
    import cpu_standin  # this directory: the stub Triton driver and the owner fixture's platform

    cpu_standin.apply_triton_driver()
    cpu_standin.apply_platform(conftest=ts_src / "tokenspeed-kernel/test/conftest.py")


ROUTE_RULE = ("route: at each row M the kernel TREE's gemm.mm selects for E4M3 [M, K] codes and uint8 [M, K/32] scales "
              "against an E4M3 [N, K] weight and uint8 [N, K/32] scales, BF16 out (mm's _mm_traits and "
              "_gemm_format_signature with block_size [1, 32], then select_kernel: the registry's filters and "
              "priorities on the gfx950 stand-in); for gluon_mm_mxfp8_gfx950 also the tile and splits of mm.py's "
              "_native_launch_config; consecutive rows with the same kernel and tile are one run, its splits the "
              "run's least and largest; with --b-preshuffled the weight carries the tree's preshuffled mark where its "
              "load would preshuffle it (N % 16 == 0, K % 32 == 0 and a large-tile shape, as "
              "TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1 loads every projection), and a large-tile row mm.psh_tile_config "
              "takes is the four-wave 128x256 tile (tile 128x256psh-gG-bB, its group size and stages)")


OUTSIDE_RULE = ("route --outside MODULE:TABLE: per --shape, the spans of --rows where TABLE (TREE's RegionTable) runs "
                "main: TABLE.outside_spans(RegionKey(platform=platform_tag(), model='any', layout='any', "
                "rows=LO, shape=(N, K)), 'rows', Span(LO, HI)); each span is routed on its own")


def outside_spans(regions, table, shapes: list[tuple[str, int, int]], lo: int, hi: int,
                  platform: str) -> list[tuple[str, int, int, int, int]]:
    """OUTSIDE_RULE's (name, N, K, first, last) spans: regions is TREE's tokenspeed_kernel.regions module, table
    its RegionTable."""
    spans = []
    for name, n, k in shapes:
        key = regions.RegionKey(platform=platform, model="any", layout="any", rows=lo, shape=(n, k))
        for span in table.outside_spans(key, "rows", regions.Span(lo, hi)):
            spans.append((name, n, k, span.lo, span.hi))
    return spans


def region_outside_spans(ts_src: Path, ref: str, shapes: list[tuple[str, int, int]], lo: int,
                         hi: int) -> list[tuple[str, int, int, int, int]]:
    """OUTSIDE_RULE on TREE: import MODULE (TREE's Python roots first, the gfx950 stand-in) and take TABLE."""
    if not (ts_src / "tokenspeed-kernel/python/tokenspeed_kernel/regions.py").is_file():
        raise SystemExit(f"compile_check.py route --outside needs a TokenSpeed with "
                         f"tokenspeed-kernel/python/tokenspeed_kernel/regions.py; {ts_src} has none")
    _load_tree(ts_src)
    import importlib

    from tokenspeed_kernel import regions

    module, _, attr = ref.partition(":")
    table = getattr(importlib.import_module(module), attr, None)
    if not isinstance(table, regions.RegionTable):
        raise SystemExit(f"compile_check.py route --outside: {ref} is not a RegionTable of {ts_src}")
    return outside_spans(regions, table, shapes, lo, hi, regions.platform_tag())


LAUNCH_FLAGS_RULE = (
    "route's launch flags: the MXFP8 launch options a tree has beside main's and its launcher turns on at a row, each "
    "printed only where it is on, so a row that launches as main does prints main's line. On the decode kernel "
    "(gluon_mm_mxfp8_decode_gfx950) lds-scales, the UE8M0 scales staged through LDS (LDS_SCALES, T1c: the launcher's "
    "B not preshuffled, no SwiGLU, dep8_regions.uses_launch_options(N, K, M) where its decode.py imports dep8_regions, "
    "and decode._lds_scales for the row's config), and scale-chunk=C, C K tiles of scales a copy (SCALE_CHUNK, T5a: "
    "decode._scale_chunk, 1 at a _PER_STAGE_SCALE_CONFIGS launch), printed when C > 1. On the 256x256 large tile "
    "(gluon_mm_mxfp8_gfx950) desc-walk and quadrant-store (T5b: DESC_WALK_ALLOWED and QUADRANT_STORE_ALLOWED as "
    "mm._large_tile_launch_options(M, N, K) gives them, or as the switches mm.MXFP8_DESC_WALK and "
    "mm.MXFP8_QUADRANT_STORE set them in a tree without it; DESC_WALK also needs an even K walk, K % MXFP8_K_UNROLL "
    "== 0). On the large tile (any tile but the preshuffled 128x256) nt-store (P2n: NT_STORE_ALLOWED where "
    "mm._nt_store_launch_option gives it, NT_STORE_RULE). A tree with none of these (main) prints none; the switches "
    "are read once, from route's environment")


NT_STORE_RULE = (
    "route's nt-store flag (r3-tk1, from r3-gemm's finding that route printed the non-temporal-store rows as unset): "
    "on a large-tile row (gluon_mm_mxfp8_gfx950, not the preshuffled 128x256 tile) of a tree whose mm.py defines "
    "_nt_store_launch_option, that function is called with the row's values by parameter name (case ignored): m, "
    "rows -> M; n -> N; k -> K; any name holding 'split' -> the row's splits (_native_launch_config's, else "
    "_mxfp8_num_splits'); ue8m0 -> True and fp32_scales -> False (route's call has UE8M0 scales); block_m, block_n -> "
    "the tile; a parameter with a default and no such name keeps its default, one without is refused. A mapping "
    "result flags the row where its NT_STORE_ALLOWED is true, any other result where it is truthy. A tree without the "
    "function prints what it did before")


def nt_store_allowed(mm, m: int, n: int, k: int, splits, block=None) -> bool:
    """NT_STORE_RULE: whether the tree's mm._nt_store_launch_option turns NT_STORE_ALLOWED on for this row."""
    fn = getattr(mm, "_nt_store_launch_option", None)
    if fn is None:
        return False
    if splits is None and hasattr(mm, "_mxfp8_num_splits"):
        splits = mm._mxfp8_num_splits(m, n, k)
    known = {"m": m, "rows": m, "n": n, "k": k, "ue8m0": True, "fp32_scales": False,
             "block_m": block[0] if block else None, "block_n": block[1] if block else None}
    args, kwargs = [], {}
    for name, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        key = name.lower()
        if "split" in key:
            value = splits
        elif key in known and known[key] is not None:
            value = known[key]
        elif param.default is not param.empty:
            continue
        else:
            raise SystemExit(f"compile_check.py route: mm._nt_store_launch_option's parameter {name!r} is none route "
                             f"knows (NT_STORE_RULE)")
        if param.kind is param.POSITIONAL_ONLY:
            args.append(value)
        else:
            kwargs[name] = value
    got = fn(*args, **kwargs)
    if hasattr(got, "get"):
        return bool(got.get("NT_STORE_ALLOWED", False))
    return bool(got)


def launch_flags(mm, mm_decode, kernel: str, m: int, n: int, k: int, decode_cfg=None, block=None,
                 marked: bool = False, a_scales=None, b_scales=None, splits=None) -> list[str]:
    """LAUNCH_FLAGS_RULE's flags of one row: mm and mm_decode are the tree's gfx950 mxfp8 mm and decode modules,
    decode_cfg the decode config of a decode-kernel row, block (BLOCK_M, BLOCK_N) the large tile's (None for the
    preshuffled tile), splits the large tile's K splits where route knows them."""
    flags = []
    if kernel == "gluon_mm_mxfp8_decode_gfx950" and hasattr(mm_decode, "_lds_scales") and decode_cfg is not None:
        regions = getattr(mm_decode, "dep8_regions", None)
        gate = regions.uses_launch_options(n, k, m) if hasattr(regions, "uses_launch_options") else True
        lds = bool(not marked and gate and mm_decode._lds_scales(decode_cfg, k, a_scales, b_scales, 0))
        chunk = 1
        if hasattr(mm_decode, "_scale_chunk") and (n, k, tuple(decode_cfg)) not in getattr(
                mm_decode, "_PER_STAGE_SCALE_CONFIGS", ()):
            chunk = mm_decode._scale_chunk(decode_cfg, k, lds)
        flags += ["lds-scales"] if lds else []
        flags += [f"scale-chunk={chunk}"] if chunk > 1 else []
    elif kernel == "gluon_mm_mxfp8_gfx950" and block == (256, 256):
        if hasattr(mm, "_large_tile_launch_options"):
            options = mm._large_tile_launch_options(m, n, k)
            walk = options.get("DESC_WALK_ALLOWED", True)
            quadrant = options.get("QUADRANT_STORE_ALLOWED", True)
        else:
            walk, quadrant = getattr(mm, "MXFP8_DESC_WALK", False), getattr(mm, "MXFP8_QUADRANT_STORE", False)
        flags += ["desc-walk"] if walk and k % getattr(mm, "MXFP8_K_UNROLL", 1) == 0 else []
        flags += ["quadrant-store"] if quadrant else []
    if kernel == "gluon_mm_mxfp8_gfx950" and block is not None and nt_store_allowed(mm, m, n, k, splits, block):
        flags += ["nt-store"]
    return flags


def mm_route(ts_src: Path, shapes: list[tuple[str, int, int]], rows: range, b_preshuffled: bool = False,
             configs: bool = False) -> list[dict]:
    """ROUTE_RULE's runs for each (name, N, K) of shapes over rows; b_preshuffled: each weight the tree's load would
    preshuffle carries its preshuffled mark (each run then records "b_preshuffled"); configs: a decode-kernel row's
    tile is its decode config ("dec" and the 8 ints, splits its SPLIT_K) and a large-tile row of a tree without
    _native_launch_config its MXFP8_BLOCK_M x MXFP8_BLOCK_N tile with _mxfp8_num_splits' splits."""
    if not (ts_src / TREE_FILES["mxfp8_large"][0]).is_file():
        raise SystemExit(f"compile_check.py route needs a TokenSpeed with {TREE_FILES['mxfp8_large'][0]}; "
                         f"{ts_src} has none")
    _load_tree(ts_src)
    import torch
    from tokenspeed_kernel.ops import gemm as ops_gemm
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm

    from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel

    if not all(hasattr(ops_gemm, f) for f in ("_mm_traits", "_gemm_format_signature")):
        raise SystemExit(f"compile_check.py route needs a TokenSpeed whose tokenspeed_kernel.ops.gemm has _mm_traits "
                         f"and _gemm_format_signature; {ts_src} has none")
    if b_preshuffled and not hasattr(ops_gemm, "MXFP8_PRESHUFFLED_ATTR"):
        raise SystemExit(f"compile_check.py route --b-preshuffled needs a TokenSpeed whose tokenspeed_kernel.ops.gemm "
                         f"has MXFP8_PRESHUFFLED_ATTR (the preshuffled weight's mark); {ts_src} has none")

    def selected(a, b, a_s, b_s, m, n, k):  # as mm selects: its traits and format signature, then the registry
        traits = ops_gemm._mm_traits(a, b, a_s, b_s, M=m, N=n, K=k, b_layout="NK", out=None,
                                     out_dtype=torch.bfloat16, alpha=None, quant="mxfp8", block_size=[1, 32],
                                     enable_pdl=False)
        signature = ops_gemm._gemm_format_signature(a, b, a_s, b_s, torch.bfloat16, "mxfp8", [1, 32])
        try:
            return select_kernel("gemm", "mm", signature, traits=traits).name
        except NoKernelFoundError:
            return "none"

    class _Cpu(torch.Tensor):  # is_cuda for the selection's device checks only
        @property
        def is_cuda(self):
            return True

    def cpu(shape, dtype):
        return torch.empty(shape, dtype=dtype).as_subclass(_Cpu)

    def preshuffles(n, k):  # ops.gemm._preshuffles_mxfp8's shape conditions (its device checks hold for the call)
        from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.preshuffle import supports_preshuffled_mxfp8_weight

        return supports_preshuffled_mxfp8_weight(n, k) and mm.supports_mxfp8_gemm_shape(1, n, k)

    def decode_config(m, n, k, marked):  # the tree's decode._choose_config for UE8M0 scales
        from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as mm_decode

        choose = mm_decode._choose_config
        if marked and "b_preshuffled" in inspect.signature(choose).parameters:
            return tuple(choose(m, n, k, False, b_preshuffled=True))
        return tuple(choose(m, n, k, False))

    try:
        from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as mm_decode
    except ImportError:  # a tree without the decode kernel has none of its flags
        mm_decode = None
    flagged = hasattr(mm_decode, "_lds_scales") or hasattr(mm, "_large_tile_launch_options") or hasattr(
        mm, "MXFP8_DESC_WALK") or hasattr(mm, "_nt_store_launch_option")  # LAUNCH_FLAGS_RULE: a tree without them
    # (main) takes none of their calls
    runs = []
    for name, n, k in shapes:
        b, b_s = cpu((n, k), torch.float8_e4m3fn), cpu((n, k // 32), torch.uint8)
        marked = b_preshuffled and preshuffles(n, k)
        if marked:
            setattr(b, ops_gemm.MXFP8_PRESHUFFLED_ATTR, True)
        for m in rows:
            a, a_s = cpu((m, k), torch.float8_e4m3fn), cpu((m, k // 32), torch.uint8)
            kernel = selected(a, b, a_s, b_s, m, n, k)
            tile, splits, block, dec = "-", None, None, None
            psh = mm.psh_tile_config(m, n, k) if marked and hasattr(mm, "psh_tile_config") else None
            if kernel == "gluon_mm_mxfp8_gfx950" and psh is not None:
                tile, splits = f"128x256psh-g{psh.group_size_m}-b{psh.num_buffers}", 1
            elif kernel == "gluon_mm_mxfp8_gfx950" and hasattr(mm, "_native_launch_config"):
                c = mm._native_launch_config(m, n, k)
                tile, splits, block = f"{c.block_m}x{c.block_n}", c.splits, (c.block_m, c.block_n)
            elif kernel == "gluon_mm_mxfp8_gfx950":
                block = (mm.MXFP8_BLOCK_M, mm.MXFP8_BLOCK_N)
                if configs:
                    tile, splits = f"{mm.MXFP8_BLOCK_M}x{mm.MXFP8_BLOCK_N}", mm._mxfp8_num_splits(m, n, k)
            elif kernel == "gluon_mm_mxfp8_decode_gfx950" and (configs or flagged):
                dec = decode_config(m, n, k, marked)
                if configs:
                    tile, splits = "dec" + ",".join(map(str, dec)), dec[6]
            flags = (launch_flags(mm, mm_decode, kernel, m, n, k, dec, block, marked, a_s, b_s, splits) if flagged
                     else [])
            last = runs[-1] if runs else None
            if (last and last["name"] == name and last["last"] == m - 1 and last["kernel"] == kernel
                    and last["tile"] == tile and last.get("launch_flags", []) == flags):
                last["last"] = m
                if splits is not None:
                    last["splits"] = [min(last["splits"][0], splits), max(last["splits"][1], splits)]
            else:
                runs.append({"name": name, "n": n, "k": k, "first": m, "last": m, "kernel": kernel, "tile": tile,
                             "splits": None if splits is None else [splits, splits],
                             **({"b_preshuffled": marked} if b_preshuffled else {}),
                             **({"launch_flags": flags} if flags else {})})
    return runs


def compile_kernel(ts_src: Path, kernel: str, profile: str = "dsv41_flash", mnk=None, config=None, selected=None,
                   stage1_tile: str = "m32", ep: int = 4, capacity: int = 1024, dense_prefill=None, topk=None,
                   fp32_scales: bool = False, grouped=None, mhc=None, b_preshuffled: bool = False, router=None,
                   index_select=None, petit_launch=None, shuffled_scales: bool = False, **switches):
    """One kernel's AMDGCN listing and its info; switches: PETIT_SWITCHES' keywords (a Petit kernel's opt-in
    variant; a count or True, absent or falsy: off); topk: _compile_sqrt_softplus_topk's keywords; grouped:
    _compile_mxfp8_grouped's; mhc: _compile_mhc's; b_preshuffled: the three mxfp8 kernels' preshuffled B; router:
    _compile_router_splitk_gemm's; petit_launch: _compile_petit_launch's (rows, input_bf16); shuffled_scales:
    mxfp8_large's weight scales in main's shuffled order."""
    unknown = sorted(set(switches) - {name for name, _, _ in PETIT_SWITCHES})
    if unknown:
        raise TypeError(f"compile_kernel() got an unexpected keyword argument {unknown[0]!r}")
    on = {name: switches[name] if name in COUNT_SWITCHES else True
          for name, _, _ in PETIT_SWITCHES if switches.get(name)}
    if kernel == "mxfp8_grouped" and _main_grouped_quant(ts_src):
        pass  # main's grouped quantizing decode GEMM stands in for grouped.py
    elif kernel in TREE_FILES and not (ts_src / TREE_FILES[kernel][0]).is_file():
        raise SystemExit(f"compile_check.py compile --kernel {kernel} needs a TokenSpeed with {TREE_FILES[kernel][0]} "
                         f"({TREE_FILES[kernel][1]}); {ts_src} has none")
    _load_tree(ts_src)
    import torch
    if kernel == "a4w4_ep_finalize":
        return _compile_a4w4_ep_finalize(profile)
    pre = {"b_preshuffled": True} if b_preshuffled else {}
    if kernel == "mxfp8_decode":
        return _compile_mxfp8_decode(*mnk, config, **pre)
    if kernel == "mxfp8_large":
        return _compile_mxfp8_large(*mnk, config, fp32_scales, **pre,
                                    **({"shuffled_scales": True} if shuffled_scales else {}))
    if kernel == "mxfp8_grouped":
        if _main_grouped_quant(ts_src):
            return _compile_mxfp8_grouped_quant(*mnk, config=config, **(grouped or {}))
        return _compile_mxfp8_grouped(*mnk, config=config, **(grouped or {}), **pre)
    if kernel == "dsv41_selected":
        return _compile_dsv41_selected(**(selected or {}))
    if kernel == "dsv41_dense_prefill":
        return _compile_dsv41_dense_prefill(**(dense_prefill or {}))
    if kernel == "replica_hash":
        return _compile_replica_hash(ts_src)
    if kernel == "eplb_routing":
        return _compile_eplb_routing()
    if kernel in TOPK_KERNELS:
        return _compile_sqrt_softplus_topk(ts_src, kernel, **(topk or {}))
    if kernel in MHC_KERNELS:
        return _compile_mhc(ts_src, kernel, **(mhc or {}))
    if kernel == "router_splitk_gemm":
        return _compile_router_splitk_gemm(ts_src, **(router or {}))
    if kernel == "dsv41_index_select":
        return _compile_dsv41_index_select(**(index_select or {}))
    if kernel == "dsv41_index_qpack":
        return _compile_dsv41_index_qpack(**(index_select or {}))
    if kernel.startswith("dsv41_codec_"):
        return _compile_dsv41_codec(kernel.removeprefix("dsv41_codec_"))
    import test_gluon_petit as t  # the owner test's config helpers
    pk = t._import_petit_kernel()
    import lib.moe.rocm.mega_moe as fwd
    mod = sys.modules[fwd.MegaMoESolutionAdapter.__module__]
    from lib.moe.rocm.mega_moe import mega_moe_two_stage_kernel as K
    if not hasattr(t, PROFILES[profile]):
        raise SystemExit(f"{ts_src} has no {profile} profile ({PROFILES[profile]} in the owner test)")
    prof = getattr(t, PROFILES[profile])
    require_megamoe_config(t)
    if kernel == "petit_launch":
        launch = dict(petit_launch or {})
        forced = launch.pop("forced_decode_modes", None) or {}
        before = force_decode_modes(mod, forced, ts_src)  # before the config and the launch objects are built
        try:
            asm, info = _compile_petit_launch(mod, megamoe_config(t, pk, prof, ep, capacity), ep, capacity, **launch)
        finally:
            restore_decode_modes(mod, before, forced)
        if forced:
            info["forced_decode_modes"] = forced_decode_modes_label(forced)
        return asm, info
    config = megamoe_config(t, pk, prof, ep, capacity)
    adapter = mod._MegaMoESolution(config._solution_id_for_tokens(1))
    hidden = adapter.Config.kHiddenSize
    u8 = lambda n: torch.empty(n, dtype=torch.uint8)  # noqa: E731
    bf = lambda *s: torch.empty(*s, dtype=torch.bfloat16)  # noqa: E731
    # a tree whose Stage1 and Combine read the (live, padded) row pair (MegaMoELiveRows) take it before Kernel
    live = lambda jit: (u8(64),) if "live_rows" in jit.arg_names else ()  # noqa: E731
    variant = PETIT_VARIANTS.get(kernel, {})
    takes = inspect.signature(adapter.Kernels).parameters
    for name, _, switch in sorted(PETIT_SWITCHES, key=lambda sw: sw[0] == "combine_reducers"):
        if name in on:  # the switch's kernels, where the tree's Kernels takes its keyword
            if name not in takes:
                raise SystemExit(f"{ts_src} has no {switch} (Kernels({name}=))")
            variant = {**variant, name: on[name]}
    # a tree with the launch whose Kernels no longer takes the variant's keyword (fuse_combine after the fused
    # combine left the adapter) cannot build it: refuse with the reason, not Kernels' TypeError
    unsupported = sorted(k for k in PETIT_VARIANTS.get(kernel, {}) if k not in takes)
    if unsupported:
        raise SystemExit(f"{ts_src} cannot build {kernel}: its Kernels takes no "
                         f"{', '.join(unsupported)} (Kernels({unsupported[0]}=))")
    t0 = time.time()
    named = {}  # PETIT_NAMED_CONSTEXPR_RULE: the jit's last arguments, by the kernel's own argument names

    def tail(jit, cfg, lds: bool = True):
        """The warmup's arguments after the runtime ones: the configuration object before #5023, or from #5023 on
        the named constexprs (and the LDS request where Invoke passes one)."""
        kw = petit_named_constexprs(jit, lambda: adapter.solution_id, lambda: mod.source_key(), kernel_args)
        if kw is None:
            return (cfg,), {}
        if lds and hasattr(K, "raw_lds_attrs"):
            kw["llvm_fn_attrs"] = K.raw_lds_attrs(cfg)
        named.update(kw)
        return (), kw

    if kernel.startswith("stage1"):
        # the fused launches, where the tree has them (checked before Kernels, which takes their switches only then)
        fused = {"stage1_fused": ("MegaMoEStage12", "TOKENSPEED_PETIT_FUSED_STAGE2"),
                 "stage1_fused_combine": ("MegaMoEStage12Combine", "TOKENSPEED_PETIT_FUSED_COMBINE")}.get(kernel)
        if fused and not hasattr(K, fused[0]):
            raise SystemExit(f"{ts_src} has no {fused[0]} ({fused[1]})")
        (s1, _, _), kernel_args = petit_kernels(adapter, (True, *STAGE1_TILES[stage1_tile], True), variant)
        tokens = bf(4, hidden) if kernel == "stage1_bf16" else u8(64)  # stage1_bf16: the BF16 rows it quantizes
        if kernel == "stage1_fused":
            # MegaMoEStage1's arguments with MegaMoEStage2's weights after its own
            a_, kw = tail(K.MegaMoEStage12, s1)
            k = K.MegaMoEStage12.warmup(u8(64), u8(64), 1, None, u8(64), u8(64), None, u8(64), 0, tokens, u8(64),
                                        u8(64), *live(K.MegaMoEStage12), *a_, num_warps=s1.kNumWarps,
                                        enable_fp_fusion=False, grid=(s1.kNumSMs,), **kw)
        elif kernel == "stage1_fused_combine":
            # MegaMoEStage12's arguments with MegaMoECombine's output (4 rows) after the weights
            a_, kw = tail(K.MegaMoEStage12Combine, s1)
            k = K.MegaMoEStage12Combine.warmup(u8(64), u8(64), 1, None, u8(64), u8(64), None, bf(4, hidden), hidden,
                                               u8(64), 0, tokens, u8(64), u8(64), *live(K.MegaMoEStage12Combine), *a_,
                                               num_warps=s1.kNumWarps, enable_fp_fusion=False, grid=(s1.kNumSMs,),
                                               **kw)
        else:
            a_, kw = tail(K.MegaMoEStage1, s1)
            k = K.MegaMoEStage1.warmup(u8(64), u8(64), 1, None, u8(64), 0, tokens, u8(64), u8(64),
                                       *live(K.MegaMoEStage1), *a_, num_warps=s1.kNumWarps, enable_fp_fusion=False,
                                       grid=(s1.kNumSMs,), **kw)
    elif kernel == "trace_ping":  # TOKENSPEED_PETIT_TRACE's clock-alignment kernel
        ping = K.MegaMoETracePingKernel(adapter.Config)
        k = K.MegaMoETracePing.warmup(u8(64), 0, 0, 0, ping, num_warps=1, grid=(1,))
    elif kernel.startswith("stage2"):
        (_, s2, _), kernel_args = petit_kernels(adapter, (True, False, False, True), variant)
        a_, kw = tail(K.MegaMoEStage2, s2)
        k = K.MegaMoEStage2.warmup(u8(64), u8(64), None, u8(64), 0, *a_, num_warps=s2.kNumWarps,
                                   enable_fp_fusion=False, grid=(s2.kStage2GridBlocks,), **kw)
    elif kernel == "combine_residual":
        (_, _, comb), kernel_args = petit_kernels(adapter, (True, False, False, True), variant)
        a_, kw = tail(K.MegaMoECombineResidual, comb, lds=False)
        k = K.MegaMoECombineResidual.warmup(bf(4, hidden), 4, hidden, bf(4, hidden), hidden, u8(64), 0, *a_,
                                            num_warps=comb.kNumWarps, enable_fp_fusion=False, grid=(comb.kNumSMs,),
                                            **kw)
    else:
        (_, _, comb), kernel_args = petit_kernels(adapter, (True, False, False, True), variant)
        a_, kw = tail(K.MegaMoECombine, comb, lds=False)  # Invoke passes the combine no LDS request
        k = K.MegaMoECombine.warmup(bf(4, hidden), 4, hidden, u8(64), 0, *live(K.MegaMoECombine), *a_,
                                    num_warps=comb.kNumWarps, enable_fp_fusion=False, grid=(comb.kNumSMs,), **kw)
    asm = k.asm["amdgcn"]
    vgpr = next((l.split()[-1] for l in asm.splitlines() if ".vgpr_count" in l), "?")
    lds = next((v for a_, v in named.get("llvm_fn_attrs", ()) if a_ == "amdgpu-lds-size"), None)
    return asm, {"kernel": kernel, "ep": ep, "capacity": capacity,
                 **({"stage1_tile": stage1_tile} if kernel.startswith("stage1") else {}), **on,
                 **({"constexprs": ",".join(f"{n}={v}" for n, v in named.items() if n not in ("SOURCES",
                                                                                                "llvm_fn_attrs"))}
                    if named else {}),
                 **({"lds": lds} if lds is not None else {}),
                 "compile_s": round(time.time() - t0, 1), "vgprs": vgpr,
                 "lds_bytes": getattr(k.metadata, "shared", None), "instructions": len(instructions(asm))}


def _petit_stage1_tile(kernel, warps):
    """Name the tile of Invoke's first warmup. FusedPrompt uses M64 weight addressing but M128 input tiles."""
    prompt = getattr(kernel, "PromptInput", None)
    config = prompt if prompt is not None else getattr(kernel, "Config", None)
    rows = getattr(config, "kGroupM", None)
    if rows is None or warps is None:
        return "unknown"
    if prompt is not None:
        return f"m{rows}_w{warps}_fused_prompt"
    return "m32" if (rows, warps) == (32, 4) else f"m{rows}_w{warps}"


PETIT_NAMED_CONSTEXPR_RULE = (
    "the per-stage Petit kernels (stage1*, stage2*, combine*) on a tree from TokenSpeed #5023 on (1c3bf6495: the "
    "jit's arguments include SOLUTION_ID) take, after the runtime arguments, the named constexprs Invoke passes: "
    "SOLUTION_ID (the adapter's solution_id), SOURCES (the tree's source_key()) and each other upper-case argument "
    "from the MegaMoESolutionAdapter.Kernels argument of the same name in lower case (EXTERNAL, M64, W8, "
    "REDUCE_ROUTES, SPLIT_HOT_EXPERTS, PIPELINED_DISPATCH, COMPUTE_INTER, ...), and the stages' LDS request "
    "(llvm_fn_attrs=raw_lds_attrs, not the combine's) as Invoke does; a constexpr with no such argument is refused. "
    "A Kernels parameter without a default that the kernel and its switches do not set (the decode modes' "
    "fuse_stage2, split_hot_experts, pipelined_dispatch, compute_inter) is passed off: 0 for a count, else False. "
    "Before #5023 the configuration object is the last argument, as before.")


def petit_kernels(adapter, first: tuple, variant: dict):
    """adapter.Kernels(*first, **variant) with every further parameter that has no default and that variant leaves
    unset passed off (PETIT_NAMED_CONSTEXPR_RULE): 0 for compute_inter and the COUNT_SWITCHES, else False. Returns
    its (stage1, stage2, combine) and every argument by name."""
    params = list(inspect.signature(adapter.Kernels).parameters.values())
    rest = dict(variant)
    for p in params[len(first):]:
        if p.name not in rest and p.default is inspect.Parameter.empty and p.kind in (
                p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            rest[p.name] = 0 if p.name in COUNT_SWITCHES else False
    by_name = {**{p.name: v for p, v in zip(params, first)}, **rest}
    return adapter.Kernels(*first, **rest), by_name


def petit_named_constexprs(jit, solution_id, source_key, kernel_args: dict) -> dict | None:
    """PETIT_NAMED_CONSTEXPR_RULE's keywords for one jit, or None for a jit from before #5023 (no SOLUTION_ID);
    solution_id and source_key are callables, called only for a jit from #5023 on."""
    names = list(getattr(jit, "arg_names", ()))
    if "SOLUTION_ID" not in names:
        return None
    kw = {}
    for name in names:
        if not name.isupper():
            continue
        if name == "SOLUTION_ID":
            kw[name] = solution_id()
        elif name == "SOURCES":
            kw[name] = source_key()
        elif name.lower() in kernel_args:
            kw[name] = kernel_args[name.lower()]
        else:
            raise SystemExit(f"compile_check.py: {getattr(jit, '__name__', jit)} takes the constexpr {name}, which "
                             "no MegaMoESolutionAdapter.Kernels argument sets (PETIT_NAMED_CONSTEXPR_RULE)")
    return kw


def _compile_petit_launch(mod, config, ep: int, capacity: int, rows: int, input_bf16: bool = False):
    """Gluon Petit's launches for one call of ``rows`` rows a rank, compiled as the tree's
    MegaMoESolutionAdapter.Invoke(params, compile_only=True) makes them: the call's own solution
    (config._solution_id_for_tokens(rows)), Invoke's kernel choice under the tree's switches, and every warmup
    keyword it passes (llvm_fn_attrs among them). The launch objects are wrapped to record each warmup; the live-row
    pair, the stream and its context are stand-ins (no device). CPU tensors stand for the weights, workspace and
    routes (uint8, as the stage kernels' compiles here take them); --input-bf16 passes BF16 rows and
    input_bf16=True. The profile's logical intermediate width goes to MegaMoEParams where it has the field.
    Returns the first launch's listing and an info dict naming each launch with its amdgpu-lds-size request and
    its listing's group segment."""
    import contextlib
    import dataclasses

    import lib.streams
    import torch

    adapter = mod._MegaMoESolution(config._solution_id_for_tokens(rows))
    C = adapter.Config
    u8 = lambda n: torch.empty(n, dtype=torch.uint8)  # noqa: E731
    bf = lambda *s: torch.empty(*s, dtype=torch.bfloat16)  # noqa: E731
    fields = {f.name for f in dataclasses.fields(mod.MegaMoEParams)}
    extra = {}
    if "logical_inter_dim" in fields:
        extra["logical_inter_dim"] = int(getattr(config, "logical_inter_dim", 0) or 0)
    if input_bf16:
        if "input_bf16" not in fields:
            raise SystemExit("compile_check.py --input-bf16 needs a TokenSpeed whose MegaMoEParams has input_bf16 "
                             "(TOKENSPEED_PETIT_FUSED_QUANT)")
        extra["input_bf16"] = True
    launches = []
    stage1_tile = "unknown"

    class _Recorded:  # a launch object whose warmup compiles and records; a real launch is refused
        def __init__(self, name, jit):
            self.name, self.jit = name, jit

        def warmup(self, *args, **kwargs):
            nonlocal stage1_tile
            t = time.time()
            k = self.jit.warmup(*args, **kwargs)
            if not launches:
                # Invoke passes Kernel last, after the live-row pair on trees that have it.
                kernel = kwargs.get("Kernel", args[-1] if args else None)
                stage1_tile = _petit_stage1_tile(kernel, kwargs.get("num_warps"))
            launches.append((self.name, kwargs.get("llvm_fn_attrs"), k, round(time.time() - t, 1)))
            return k

        def __getitem__(self, grid):
            raise RuntimeError("compile_check.py petit_launch compiles only")

    names = [n for n in PETIT_LAUNCH_STAGES if hasattr(mod, n)]
    saved = {n: getattr(mod, n) for n in (*names, "MegaMoELiveRows")}
    saved_stream, saved_native = torch.cuda.stream, lib.streams.native_stream
    params = mod.MegaMoEParams(
        out=bf(4, C.kHiddenSize), output_row_stride=C.kHiddenSize, w13=u8(64), w2=u8(64), scales_w13=u8(64),
        scales_w2=u8(64), input_tokens=bf(4, C.kHiddenSize) if input_bf16 else u8(64), input_topk_ids=u8(64),
        input_topk_weights=u8(64), num_tokens=rows, hidden_size=C.kComputeHiddenSize, inter_dim=C.kInterDim,
        w13_bias=None, w2_bias=None, workspace=u8(64), rank=0, reduce_routes=True, **extra)
    t0 = time.time()
    try:
        for n in names:
            setattr(mod, n, _Recorded(n, saved[n]))
        mod.MegaMoELiveRows = lambda device: u8(64)
        lib.streams.native_stream = lambda stream, device: None
        torch.cuda.stream = lambda stream: contextlib.nullcontext()
        status = adapter.Invoke(params, True)
    finally:
        for n, v in saved.items():
            setattr(mod, n, v)
        torch.cuda.stream, lib.streams.native_stream = saved_stream, saved_native
    if status != 0 or not launches:
        raise SystemExit(f"compile_check.py petit_launch: Invoke returned {status} with {len(launches)} launches")

    def lds(attrs):
        return next((v for k, v in (attrs or ()) if k == "amdgpu-lds-size"), "-")

    desc = ",".join(f"{n}:lds={lds(a)}:group_segment={_asm_field(k.asm['amdgcn'], '.amdhsa_group_segment_fixed_size')}"
                    for n, a, k, _ in launches)
    asm = launches[0][2].asm["amdgcn"]
    listings = petit_launch_listings([(n, k.asm["amdgcn"]) for n, _, k, _ in launches])
    return asm, {"kernel": "petit_launch", "ep": ep, "capacity": capacity, "rows": rows,
                 "stage1_tile": stage1_tile,
                 **({"input_bf16": True} if input_bf16 else {}),
                 **({"logical_inter_dim": extra["logical_inter_dim"]} if "logical_inter_dim" in extra else {}),
                 "launches": desc, "launch_compile_s": ",".join(f"{n}:{s}" for n, _, _, s in launches),
                 "compile_s": round(time.time() - t0, 1),
                 "vgprs": _asm_field(asm, ".vgpr_count:"), "instructions": len(instructions(asm)),
                 "listings": listings}


def petit_launch_listings(launches: list[tuple[str, str]]) -> dict[str, str]:
    """PETIT_LAUNCH_LISTING_RULE's file names for one call's launches, in launch order: {file name: listing}."""
    seen, out = {}, {}
    for name, asm in launches:
        seen[name] = seen.get(name, 0) + 1
        out[f"{name}.s" if seen[name] == 1 else f"{name}-{seen[name]}.s"] = asm
    return out


def _compile_replica_hash(ts_src: Path):
    """The per-route hashed replica choice's kernel (tokenspeed_kernel/ops/moe/_triton/replica_hash.py, where the
    tree has it) as triton_dispatch_topk_ids_hashed launches it for DeepSeek V4.1 Flash with 32 redundant experts:
    int32 top-6 ids, a [384, 8] replica table (up to 8 replicas an expert), a 32-bit salt."""
    import torch
    try:
        from tokenspeed_kernel.ops.moe._triton import replica_hash as R
    except ImportError:
        raise SystemExit(f"{ts_src} has no per-route replica kernel (tokenspeed_kernel/ops/moe/_triton/replica_hash.py)")
    ids = torch.empty((582, 6), dtype=torch.int32)
    t0 = time.time()
    k = R._dispatch_topk_ids_hashed_kernel.warmup(
        ids, torch.empty((384, 8), dtype=torch.int32), torch.empty(384, dtype=torch.int32), torch.empty_like(ids),
        ids.numel(), 3888319358, 384, MAX_REPLICAS=8, BLOCK=R._BLOCK, num_warps=4,
        grid=(-(-ids.numel() // R._BLOCK),))
    asm = k.asm["amdgcn"]
    return asm, {"kernel": "replica_hash", "compile_s": round(time.time() - t0, 1),
                 "vgprs": _asm_field(asm, ".vgpr_count:"), "sgprs": _asm_field(asm, ".sgpr_count:"),
                 "lds_bytes": getattr(k.metadata, "shared", None), "instructions": len(instructions(asm))}


def _compile_eplb_routing():
    """Online EPLB's routing launch (MegaMoE's routing-only staging kernel) through the tree's own
    stage_mega_moe_routing_inputs, its launch turned into a compile (JITFunction.warmup at the same grid), with the
    arguments dispatch_topk_ids_eplb passes: int32 top-6 ids of 582 rows, the FP32 weights as input and output, a new
    int32 id output, and an EplbDispatch of a [384, 33] replica table, int64 counters for 416 slots, the recording
    gate and source rank 3, with a boolean live-row mask."""
    import torch
    from tokenspeed_kernel.ops.moe import EplbDispatch
    from tokenspeed_kernel.ops.moe._deep_gemm import mega_moe_stage as S

    rows, top_k, experts, width, slots = 582, 6, 384, 33, 416
    ids = torch.zeros((rows, top_k), dtype=torch.int32)
    weights = torch.zeros((rows, top_k), dtype=torch.float32)
    dispatch = EplbDispatch(torch.zeros((experts, width), dtype=torch.int32),
                            torch.ones(experts, dtype=torch.int32), torch.zeros(slots, dtype=torch.int64),
                            torch.zeros((), dtype=torch.bool), 3)
    jit, compiled = S._stage_mxfp4_mega_moe_inputs_kernel, []

    class _Compile:  # kernel[grid](*args, **kwargs) compiles instead of launching
        def __getitem__(self, grid):
            return lambda *args, **kwargs: compiled.append(jit.warmup(*args, grid=grid, **kwargs))

    t0 = time.time()
    S._stage_mxfp4_mega_moe_inputs_kernel = _Compile()
    try:
        S.stage_mega_moe_routing_inputs(weights, ids, torch.zeros_like(ids), weights, None,
                                        (dispatch, torch.ones(rows, dtype=torch.bool)))
    finally:
        S._stage_mxfp4_mega_moe_inputs_kernel = jit
    (k,) = compiled
    asm = k.asm["amdgcn"]
    return asm, {"kernel": "eplb_routing", "rows": rows, "block_m": S._stage_block_m(rows),
                 "compile_s": round(time.time() - t0, 1), "vgprs": _asm_field(asm, ".vgpr_count:"),
                 "sgprs": _asm_field(asm, ".sgpr_count:"), "lds_bytes": getattr(k.metadata, "shared", None),
                 "instructions": len(instructions(asm))}


def _compile_sqrt_softplus_topk(ts_src: Path, kernel: str, routing: str = "bias", splits: int = 1,
                                route_remap: int = 0):
    """The router's sqrt-softplus top-k as its launcher launches it (triton_sqrt_softplus_topk or
    launch_gluon_sqrt_softplus_topk_gfx950), the JIT launch replaced by warmup() (compile only) and the launcher's
    device check bypassed: CPU tensors, 582 rows x 384 experts, top-6, renormalized, no scores. ``routing``: "bias"
    (the correction bias) or "hash" (a token-id table). ``splits`` (Gluon only): FP32 split-K partials. ``route_remap``
    R > 0: the launch with route_remap, the ids mapped to expert slots over an R-column table in the epilogue.
    ``splits`` on the Triton top-k: a tree whose kernel has SPLITS (refused otherwise)."""
    import torch
    if kernel == "sqrt_softplus_topk":
        from tokenspeed_kernel.ops.moe._triton import sqrt_softplus_topk as mod
        jit, attr, launcher = mod._sqrt_softplus_topk_kernel, "_sqrt_softplus_topk_kernel", "triton_sqrt_softplus_topk"
    else:
        from tokenspeed_kernel_amd.ops.gfx950.moe import sqrt_softplus_topk as mod
        jit, attr = mod.gluon_sqrt_softplus_topk_gfx950, "gluon_sqrt_softplus_topk_gfx950"
        launcher = "launch_gluon_sqrt_softplus_topk_gfx950"
    if splits > 1 and kernel == "sqrt_softplus_topk" and "SPLITS" not in inspect.signature(jit.fn).parameters:
        raise SystemExit(f"{ts_src} has no split-K partials in the Triton top-k (_sqrt_softplus_topk_kernel SPLITS)")
    if route_remap and "route_remap" not in inspect.signature(getattr(mod, launcher)).parameters:
        raise SystemExit(f"{ts_src} has no fused route remap ({launcher}(route_remap=), "
                         "TOKENSPEED_DSV41_ROUTER_FUSED_REMAP)")
    compiled = {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled["k"] = jit.warmup(*args, grid=grid, **kwargs)
            return launch

    class _Cpu(torch.Tensor):  # is_cuda for the launcher's device check only
        @property
        def is_cuda(self):
            return True

    rows, experts, top_k = 582, 384, 6
    shape = (splits, rows, experts) if splits > 1 else (rows, experts)
    logits = torch.zeros(shape, dtype=torch.float32).as_subclass(_Cpu)
    bias = torch.zeros(experts, dtype=torch.float32)
    table = torch.zeros((1024, top_k), dtype=torch.int32) if routing == "hash" else None
    token_ids = torch.zeros(rows, dtype=torch.int32) if routing == "hash" else None
    remap = {}
    if route_remap:
        remap["route_remap"] = (torch.zeros((experts, route_remap), dtype=torch.int32),
                                torch.ones(experts, dtype=torch.int32), 3888319358)
    args = (logits, top_k, True, bias, table, token_ids, False, 1.0)
    if kernel == "sqrt_softplus_topk":
        args += (torch.float32,)
    setattr(mod, attr, _Warmup())
    t0 = time.time()
    try:
        getattr(mod, launcher)(*args, **remap)
    finally:
        setattr(mod, attr, jit)
    k = compiled["k"]
    asm = k.asm["amdgcn"]
    return asm, {"kernel": kernel, "routing": routing,
                 **({"splits": splits} if kernel != "sqrt_softplus_topk" or splits > 1 else {}),
                 "route_remap": route_remap, "compile_s": round(time.time() - t0, 1),
                 "vgprs": _asm_field(asm, ".vgpr_count:"), "sgprs": _asm_field(asm, ".sgpr_count:"),
                 "lds_bytes": getattr(k.metadata, "shared", None), "instructions": len(instructions(asm))}


def _compile_router_splitk_gemm(ts_src: Path, rows: int = 470, config=None):
    """The gfx950 split-K router gate GEMM as launch_gluon_router_splitk_gemm_gfx950 launches it at ``rows`` rows of
    DeepSeek V4.1 Flash's gate (BF16 x [rows, 5120] by [384, 5120]) with its row bucket's config, or ``config``
    (BLOCK_M, BLOCK_N, BLOCK_K, K_ITERS[, WAVES[, XCD_SLABS]]), the JIT launch replaced by warmup() (compile only);
    CPU tensors. The line's "waves" is the launch's num_warps, "workgroups" its grid's product."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.moe import router_gemv as mod
    if not hasattr(mod, "launch_gluon_router_splitk_gemm_gfx950"):
        raise SystemExit(f"{ts_src} has no split-K router GEMM (launch_gluon_router_splitk_gemm_gfx950)")
    jit, compiled = mod.gluon_router_splitk_gemm_gfx950, {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled["k"], compiled["grid"] = jit.warmup(*args, grid=grid, **kwargs), grid
            return launch

    hidden, experts = 5120, 384
    chosen = tuple(config) if config else mod.router_splitk_config(rows)
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    w = torch.zeros((experts, hidden), dtype=torch.bfloat16)
    mod.gluon_router_splitk_gemm_gfx950 = _Warmup()
    t0 = time.time()
    try:
        mod.launch_gluon_router_splitk_gemm_gfx950(x, w, chosen)
    finally:
        mod.gluon_router_splitk_gemm_gfx950 = jit
    k, grid = compiled["k"], compiled["grid"]
    waves = getattr(k.metadata, "num_warps", None)
    asm = k.asm["amdgcn"]
    return asm, {"kernel": "router_splitk_gemm", "rows": rows, "config": ",".join(map(str, chosen)),
                 "splits": mod.router_splitk_splits(hidden, chosen), "waves": waves,
                 "workgroups": math.prod(grid),
                 "compile_s": round(time.time() - t0, 1), "vgprs": _asm_field(asm, ".vgpr_count:"),
                 "sgprs": _asm_field(asm, ".sgpr_count:"), "lds_bytes": getattr(k.metadata, "shared", None),
                 "instructions": len(instructions(asm))}


def _compile_mhc(ts_src: Path, kernel: str, rows: int = 450, consumer: str = "attention"):
    """One mHC seam kernel at hidden 5120 and ``rows`` rows as its launcher launches it (mhc.py's launch_gluon_*),
    every JIT launch of the module replaced by warmup() (compile only); CPU tensors pass the launchers' checks.
    ``consumer``: "attention" (the layer input quantized to group-32 E4M3 / UE8M0) or "ffn" (BF16 only)."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950 import mhc as mod
    if kernel == "mhc_seam" and not hasattr(mod, "launch_gluon_mhc_seam_gfx950"):
        raise SystemExit(f"{ts_src} has no one-launch mHC seam (launch_gluon_mhc_seam_gfx950, "
                         "TOKENSPEED_DSV41_FUSED_MHC_SEAM)")
    if kernel == "mhc_post_apply_pre" and not hasattr(mod, "launch_gluon_mhc_post_apply_pre_gfx950"):
        raise SystemExit(f"{ts_src} has no fused mHC post and apply-pre (launch_gluon_mhc_post_apply_pre_gfx950)")
    form = None
    if kernel in MHC_FOLD_KERNELS:
        if not hasattr(mod, "launch_gluon_mhc_post_apply_pre_mixes_gfx950"):
            raise SystemExit(f"{ts_src} has no folded mHC seam (launch_gluon_mhc_post_apply_pre_mixes_gfx950)")
        form = MHC_FOLD_FORMS.get(kernel)
        if form and not (hasattr(mod, MHC_KERNELS[kernel]) and hasattr(mod, form[0])):
            raise SystemExit(f"{ts_src} has no folded mHC seam's {form[2]} ({MHC_KERNELS[kernel]}, {form[0]})")
    compiled = {}
    hidden, quant = 5120, consumer == "attention"
    bf = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)  # noqa: E731
    f32 = lambda *s: torch.zeros(*s, dtype=torch.float32)  # noqa: E731
    residual, x, weight = bf(rows, 4, hidden), bf(rows, hidden), bf(hidden)
    pre, post, comb = f32(rows, 4), f32(rows, 4, 1), f32(rows, 4, 4)
    fn, scale, base = f32(24, 4 * hidden), f32(3), f32(24)
    saved = {n: getattr(mod, n) for n in MHC_KERNELS.values() if hasattr(mod, n)}
    if kernel in MHC_PREPARED:
        for name in ("gluon_mhc_shifted_post_pre_norm_finish_gfx950", "gluon_mhc_shifted_finish_decode_gfx950"):
            saved[name] = getattr(mod, name)
    switch = getattr(mod, form[0]) if form else None
    for n, jit in saved.items():
        setattr(mod, n, _WarmupLaunch(jit, compiled, n))
    t0 = time.time()
    try:
        if kernel in MHC_PREPARED:
            from types import SimpleNamespace
            from unittest.mock import patch

            launcher = mod.launch_gluon_mhc_shifted_post_pre_norm_gfx950
            extra = {}
            if kernel.endswith(("_reader", "_probe")):
                extra["addend"] = torch.empty_like(x)
            if kernel.endswith("_probe"):
                target = getattr(mod, MHC_KERNELS[kernel])
                warmup = target.kernel.warmup
                target.kernel = SimpleNamespace(warmup=lambda *args, **kw: warmup(
                    *args, rounded=torch.empty_like(x), **kw))
            with patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(
                    multi_processor_count=256)), patch.object(mod, "_mega_mhc_counters",
                                                             return_value=torch.zeros(1536, dtype=torch.int32)):
                launcher(x, residual, pre, post.view(rows, 4), comb, bf(4, 24, 4 * hidden), scale, base,
                         1e-20, 1e-6, 20, weight, 1e-20, quant, **extra)
            if MHC_KERNELS[kernel] not in compiled:
                raise SystemExit(f"expected {kernel} at {rows} rows, saw {list(compiled)}")
        elif kernel == "mhc_post":
            mod.launch_gluon_mhc_post_gfx950(x, residual, post, comb)
        elif kernel in ("mhc_mixes_project", "mhc_mixes_reduce"):
            mod.launch_gluon_mhc_mixes_gfx950(residual, fn, scale, base, 1e-20, 1e-6, 20)
        elif kernel == "mhc_apply_pre":
            mod.launch_gluon_mhc_apply_pre_gfx950(residual, pre, weight, 1e-20, quant)
        elif kernel == "mhc_post_apply_pre":
            mod.launch_gluon_mhc_post_apply_pre_gfx950(x, residual, post, comb, pre, weight, 1e-20, quant)
        elif kernel in MHC_FOLD_KERNELS:
            if form:  # the form's module switch, as its environment variable sets it at import
                setattr(mod, form[0], form[1])
            mod.launch_gluon_mhc_post_apply_pre_mixes_gfx950(x, residual, post, comb, pre, weight, 1e-20, quant, fn,
                                                             scale, base, 1e-20, 1e-6, 20)
        else:
            counters = torch.zeros(mod.SEAM_NUM_COUNTERS, dtype=torch.int32)
            mod.launch_gluon_mhc_seam_gfx950(x, residual, pre, post.view(rows, 4), comb, fn, scale, base, 1e-20,
                                             1e-6, 20, weight, 1e-20, quant, counters)
    finally:
        for n, jit in saved.items():
            setattr(mod, n, jit)
        if form:
            setattr(mod, form[0], switch)
    k_, grid, _ = compiled[MHC_KERNELS[kernel]]
    asm, info = _listing_info(k_)
    return asm, {"kernel": kernel, "name": MHC_KERNELS[kernel], "rows": rows, "consumer": consumer,
                 "grid": "x".join(map(str, grid)), "compile_s": round(time.time() - t0, 1), **info}


def _compile_a4w4_ep_finalize(profile: str):
    """ep_route_finalize's kernel as the registration launches it (FP32 weights, BF16 routes and output)."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import ep_route_finalize as F
    top_k = {"dsv41_flash": 6, "dsv41_flash_dspark": 3}[profile]
    rows, hidden = 6, 5120
    t0 = time.time()
    k = F._ep_route_finalize_kernel.warmup(
        torch.empty(rows * top_k, hidden, dtype=torch.bfloat16), torch.empty(rows * top_k, dtype=torch.int32),
        torch.empty(rows, top_k, dtype=torch.float32), torch.empty(rows, hidden, dtype=torch.bfloat16),
        hidden, hidden, top_k, 1, hidden, TOPK=top_k, BLOCK_N=F.EP_ROUTE_FINALIZE_BLOCK_N, num_warps=4,
        enable_fp_fusion=False, grid=(rows, -(-hidden // F.EP_ROUTE_FINALIZE_BLOCK_N)))
    asm = k.asm["amdgcn"]
    vgpr = next((l.split()[-1] for l in asm.splitlines() if ".vgpr_count" in l), "?")
    return asm, {"kernel": "a4w4_ep_finalize", "compile_s": round(time.time() - t0, 1), "vgprs": vgpr,
                 "lds_bytes": getattr(k.metadata, "shared", None), "instructions": len(instructions(asm)),
                 "fma": sum(1 for i in instructions(asm) if "fma" in i.split()[0])}


def _asm_field(asm: str, key: str):
    return next((l.split()[-1] for l in asm.splitlines() if l.strip().startswith(key)), "?")


def _require_preshuffle(fn, what: str) -> None:
    if "b_preshuffled" not in inspect.signature(fn).parameters:
        raise SystemExit(f"compile_check.py --b-preshuffled needs a TokenSpeed whose {what} takes b_preshuffled")


def _compile_mxfp8_decode(m: int, n: int, k: int, config=None, b_preshuffled: bool = False):
    """The decode GEMM as decode._launch launches it, with its JIT launch replaced by warmup() (compile only):
    split-K scratch and the counter check, which need a device, become CPU stand-ins. ``b_preshuffled``: B as the
    preshuffled weight (decode._launch's b_preshuffled). On a tree whose _launch takes ``swiglu`` and
    ``B_preshuffled`` positionally (main's, #4688) the launch passes no epilogue and, with
    ``b_preshuffled``, B as its own preshuffled copy, with the config main's _choose_preshuffled_config picks."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as dec
    # TokenSpeed main's decode._launch (#4578, #4688) takes the SwiGLU epilogue and main's preshuffled weight
    # positionally after the counters: (..., counters, swiglu, B_preshuffled); None, None is the plain launch.
    main_launch = "swiglu" in inspect.signature(dec._launch).parameters
    pre = {}
    if b_preshuffled and not main_launch:
        _require_preshuffle(dec._launch, "decode._launch")
        pre = {"b_preshuffled": True}
    if not config and b_preshuffled and main_launch:
        # main's launcher: the preshuffled weight's own config where its table has one (main's launcher reads the
        # canonical weight at a row without one)
        config = dec._choose_preshuffled_config(m, n, k)
        if config is None:
            raise SystemExit(f"compile_check.py --kernel mxfp8_decode --b-preshuffled: this tree's "
                             f"_choose_preshuffled_config has no config for M={m} N={n} K={k} (give --config)")
    if not config:
        # a tree whose _choose_config takes fp32_scales (the FP32 block-scale contract) gets the UE8M0 one, and
        # one whose _choose_config takes b_preshuffled (the preshuffled weight's own entries) the preshuffled one
        params = inspect.signature(dec._choose_config).parameters
        native = (False,) if "fp32_scales" in params else ()
        layout = {"b_preshuffled": True} if b_preshuffled and "b_preshuffled" in params else {}
        config = dec._choose_config(m, n, k, *native, **layout)
    config = tuple(config)
    kernel = dec.gluon_mm_mxfp8_decode_gfx950
    compiled = {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled["k"] = kernel.warmup(*args, grid=grid, **kwargs)
                compiled["grid"] = grid
                compiled["kwargs"] = kwargs
            return launch

    a = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    a_s = torch.empty((m, k // 32), dtype=torch.uint8)
    b_s = torch.empty((n, k // 32), dtype=torch.uint8)
    c = torch.empty((m, n), dtype=torch.bfloat16)
    counters = torch.zeros(1 << 16, dtype=torch.int32)
    saved = (dec.gluon_mm_mxfp8_decode_gfx950, dec._get_partial_scratch, dec.check_splitk_counters)
    dec.gluon_mm_mxfp8_decode_gfx950 = _Warmup()
    dec._get_partial_scratch = lambda device, numel: torch.empty((numel,), dtype=torch.float32)
    dec.check_splitk_counters = lambda *args: None
    t0 = time.time()
    try:
        if main_launch:
            # main's _launch: (A, B, A_scales, B_scales, C, config, counters, swiglu, B_preshuffled)
            dec._launch(a, b, a_s, b_s, c, config, counters, None, b if b_preshuffled else None)
        else:
            dec._launch(a, b, a_s, b_s, c, config, counters, **pre)
    finally:
        dec.gluon_mm_mxfp8_decode_gfx950, dec._get_partial_scratch, dec.check_splitk_counters = saved
    k_ = compiled["k"]
    asm = k_.asm["amdgcn"]
    return asm, {"kernel": "mxfp8_decode", "mnk": f"{m},{n},{k}", "config": ",".join(map(str, config)),
                 **({"b_preshuffled": True} if b_preshuffled else {}),
                 # the staged-scale launch arguments where the tree's launcher passes them (LDS_SCALES,
                 # SCALE_CHUNK: the C=1024 campaign's T1c and T5a)
                 **{name.lower(): getattr(v, "value", v) for name, v in compiled["kwargs"].items()
                    if name in ("LDS_SCALES", "SCALE_CHUNK")},
                 "grid": compiled["grid"][0], "compile_s": round(time.time() - t0, 1),
                 "vgprs": _asm_field(asm, ".vgpr_count:"), "agprs": _asm_field(asm, ".agpr_count:"),
                 "sgprs": _asm_field(asm, ".sgpr_count:"), "vgpr_spill": _asm_field(asm, ".vgpr_spill_count:"),
                 "sgpr_spill": _asm_field(asm, ".sgpr_spill_count:"),
                 "scratch_bytes": _asm_field(asm, ".private_segment_fixed_size:"),
                 "lds_bytes": getattr(k_.metadata, "shared", None), "instructions": len(instructions(asm))}


class _WarmupLaunch:
    """``kernel[grid](...)`` -> ``kernel.warmup(..., grid=grid)``: compile only, nothing launched;
    ``compiled[key]`` becomes (the compiled kernel, the grid, the launch's keyword arguments)."""

    def __init__(self, kernel, compiled: dict, key: str):
        self.kernel, self.compiled, self.key = kernel, compiled, key

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.compiled[self.key] = (self.kernel.warmup(*args, grid=grid, **kwargs), grid, kwargs)
        return launch


def _listing_info(k_) -> tuple[str, dict]:
    """A compiled kernel's AMDGCN listing and the resources dsv41_selected prints, with its MFMA count."""
    asm = k_.asm["amdgcn"]
    res = _resources(asm)
    listed = instructions(asm)
    return asm, {**{k: res[k] for k in ("vgprs", "agprs", "total_vgprs", "sgprs", "vgpr_spill", "sgpr_spill",
                                        "scratch_bytes", "occupancy_waves_per_simd")},
                 "lds_bytes": getattr(k_.metadata, "shared", None), "instructions": len(listed),
                 "mfma": sum(1 for i in listed if i.startswith("v_mfma"))}


def _compile_mxfp8_large(m: int, n: int, k: int, config=None, fp32_scales: bool = False,
                         b_preshuffled: bool = False, shuffled_scales: bool = False):
    """The UE8M0 large-tile GEMM as launch_gluon_mm_mxfp8_gfx950 launches it, with its JIT launches replaced by
    warmup() (compile only), its CUDA-device check seeing CPU tensors as device tensors and the split-K scratch a CPU
    stand-in. ``config`` (block_m, block_n, splits) is installed for row M only, as a one-row _NATIVE_TUNED_CONFIGS
    override (the kernel benchmark's large_tile_config), and read at row M whatever the tree's regions say: a tree
    whose _native_launch_config reads that table only where dep8_regions.uses_tables(N, K, M) holds (the DEP8 table's
    TABLES rows; elsewhere main's 256x256 policy) gets uses_tables forced for this N, K and M during the call,
    restored after (the launch options, dep8_regions.uses_launch_options, stay the row's own). A compile whose
    BLOCK_M, BLOCK_N and SPLITS still differ from ``config`` exits 2 naming both (CONFIG_MISMATCH_EXIT); without
    ``config`` the tree's own _native_launch_config decides.
    ``fp32_scales``: the FP32 block-scale contract ([128, 128] blocks), its config from the tree's
    _fp32_launch_config. ``b_preshuffled``: B as the preshuffled weight (b_preshuffled=True). ``shuffled_scales``:
    the weight scales also passed in main's (#4563) shuffled order, shuffled_B_scales, as main's served call does
    (the launcher reads them where its async scale mode and tile take them)."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm
    pre = {}
    if b_preshuffled:
        _require_preshuffle(mm.launch_gluon_mm_mxfp8_gfx950, "launch_gluon_mm_mxfp8_gfx950")
        pre = {"b_preshuffled": True}
    if shuffled_scales and "shuffled_B_scales" not in inspect.signature(mm.launch_gluon_mm_mxfp8_gfx950).parameters:
        raise SystemExit("compile_check.py --shuffled-scales needs a TokenSpeed whose launch_gluon_mm_mxfp8_gfx950 "
                         "takes shuffled_B_scales (main's #4563)")
    if not hasattr(mm, "_native_launch_config") and config:
        raise SystemExit("compile_check.py --kernel mxfp8_large --config needs a TokenSpeed whose mm.py has "
                         "_native_launch_config (_NATIVE_TUNED_CONFIGS)")
    compiled = {}

    class _Cpu(torch.Tensor):  # is_cuda for the launcher's device check only
        @property
        def is_cuda(self):
            return True

    def cpu(shape, dtype):
        return torch.empty(shape, dtype=dtype).as_subclass(_Cpu)

    a = cpu((m, k), torch.float8_e4m3fn)
    b = cpu((n, k), torch.float8_e4m3fn)
    if fp32_scales:
        a_s = cpu((m, -(-k // 128)), torch.float32)
        b_s = cpu((-(-n // 128), -(-k // 128)), torch.float32)
    else:
        a_s = cpu((m, k // 32), torch.uint8)
        b_s = cpu((n, k // 32), torch.uint8)
    if shuffled_scales:
        pre["shuffled_B_scales"] = cpu((n, k // 32), torch.uint8)
    names = ("gluon_mm_mxfp8_gfx950", "gluon_mm_mxfp8_reduce_gfx950")
    saved = {name: getattr(mm, name) for name in names}
    # A tree with the four-wave 128x256 preshuffled tile (psh_tile.py) launches it from its own module where
    # mm selects it (a preshuffled weight at _PSH_TILE_ROWS): compiled the same way, listed instead of the
    # 256x256 kernel.
    try:
        from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import psh_tile
    except ImportError:
        psh_tile = None
    psh_name = "gluon_mm_mxfp8_psh_gfx950"
    psh_saved = getattr(psh_tile, psh_name, None)
    saved_scratch = mm.growing_stream_scratch
    table = getattr(mm, "_NATIVE_TUNED_CONFIGS", None)
    missing = object()
    saved_entry = table.get((n, k), missing) if table is not None else missing
    # the DEP8 regions gate mm's reading of the table by the row (dep8_regions.uses_tables): forced for this launch
    regions = getattr(mm, "dep8_regions", None)
    saved_uses_tables = getattr(regions, "uses_tables", None) if config else None
    if config:
        table[(n, k)] = ((m, m, mm._NativeLaunchConfig(*config)),)
    if saved_uses_tables is not None:
        if not saved_uses_tables(n, k, m):
            print(f"compile_check.py: mxfp8_large mnk={m},{n},{k}: dep8_regions runs no tables at these rows; "
                  f"--config's entry is read there for this compile (uses_tables forced)", file=sys.stderr)
        regions.uses_tables = lambda n_, k_, rows, _orig=saved_uses_tables: (
            (n_, k_, rows) == (n, k, m) or _orig(n_, k_, rows))
    for name in names:
        setattr(mm, name, _WarmupLaunch(saved[name], compiled, name))
    if psh_saved is not None:
        setattr(psh_tile, psh_name, _WarmupLaunch(psh_saved, compiled, psh_name))
    mm.growing_stream_scratch = lambda key, numel, dtype, device: torch.empty((numel,), dtype=dtype)
    t0 = time.time()
    try:
        mm.launch_gluon_mm_mxfp8_gfx950(a, b, a_s, b_s, torch.bfloat16, alpha=None,
                                        block_size=[128, 128] if fp32_scales else [1, 32], out=None, **pre)
    except Exception as e:  # the compiler's refusal of a tile: its message (MLIR's diagnostics precede it on stderr)
        if type(e).__name__ != "CompilationError" and str(e) != "error encountered during parsing":
            raise
        print(f"mxfp8_large mnk={m},{n},{k} config={','.join(map(str, config or ()))} compile error: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        for name in names:
            setattr(mm, name, saved[name])
        if psh_saved is not None:
            setattr(psh_tile, psh_name, psh_saved)
        mm.growing_stream_scratch = saved_scratch
        if saved_uses_tables is not None:
            regions.uses_tables = saved_uses_tables
        if config:
            if saved_entry is missing:
                table.pop((n, k), None)
            else:
                table[(n, k)] = saved_entry
    if config:
        launched = compiled.get(psh_name) or compiled["gluon_mm_mxfp8_gfx950"]
        kw = launched[2]
        got = (kw["BLOCK_M"], kw["BLOCK_N"], 1 if psh_name in compiled else kw["SPLITS"])
        got = tuple(int(getattr(v, "value", v)) for v in got)
        if got != tuple(config):
            print(f"compile_check.py: mxfp8_large mnk={m},{n},{k}: --config {','.join(map(str, config))} was not "
                  f"compiled: the tree's launcher compiled config={','.join(map(str, got))} "
                  f"({psh_name if psh_name in compiled else 'gluon_mm_mxfp8_gfx950'})", file=sys.stderr)
            raise SystemExit(CONFIG_MISMATCH_EXIT)
    if psh_name in compiled:
        k_, grid, kw = compiled[psh_name]
        asm, info = _listing_info(k_)
        mfma = {i.split()[0] for i in instructions(asm) if i.startswith("v_mfma")}
        return asm, {"kernel": "mxfp8_large", "mnk": f"{m},{n},{k}", "b_preshuffled": bool(kw.get("B_PRESHUFFLED", True)), "launch": psh_name,
                     "config": f"{kw['BLOCK_M']},{kw['BLOCK_N']},1", "waves": "1x4",
                     "buffers": kw["NUM_BUFFERS"], "group_size_m": kw["GROUP_SIZE_M"], "grid": grid[0],
                     "reduce": False, "compile_s": round(time.time() - t0, 1), **info,
                     "mfma_op": ",".join(sorted(mfma))}
    k_, grid, kw = compiled["gluon_mm_mxfp8_gfx950"]
    asm, info = _listing_info(k_)
    mfma = {i.split()[0] for i in instructions(asm) if i.startswith("v_mfma")}
    scale_mode = {0: "direct", 1: "async", 2: "preload"}.get(int(getattr(kw["SCALE_MODE"], "value", kw["SCALE_MODE"])))
    shuffled = kw.get("SHUFFLED_B_SCALES")
    return asm, {"kernel": "mxfp8_large", "mnk": f"{m},{n},{k}", **({"scales": "fp32"} if fp32_scales else {}),
                 **({"b_preshuffled": True} if b_preshuffled else {}),
                 **({"shuffled_scales": bool(getattr(shuffled, "value", shuffled))} if shuffled_scales else {}),
                 "config": f"{kw['BLOCK_M']},{kw['BLOCK_N']},{kw['SPLITS']}",
                 "waves": f"{kw['WARPS_M']}x{kw['WARPS_N']}", "scale_mode": scale_mode, "grid": grid[0],
                 "reduce": "gluon_mm_mxfp8_reduce_gfx950" in compiled, "compile_s": round(time.time() - t0, 1),
                 **info, "mfma_op": ",".join(sorted(mfma))}


# compile --kernel mxfp8_large --config: the compiled BLOCK_M, BLOCK_N, SPLITS differ from the request
CONFIG_MISMATCH_EXIT = 2

GROUPED_QUANT_RULE = "def launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950("


def _main_grouped_quant(ts_src: Path) -> bool:
    """Whether TREE has main's grouped quantizing decode GEMM (decode.py's GROUPED_QUANT_RULE line) and not the
    final build's grouped.py, whose launcher mxfp8_grouped then compiles instead."""
    if (ts_src / TREE_FILES["mxfp8_grouped"][0]).is_file():
        return False
    decode = ts_src / TREE_FILES["mxfp8_decode"][0]
    return decode.is_file() and GROUPED_QUANT_RULE in decode.read_text()


def _compile_mxfp8_grouped_quant(m: int, n: int, k: int, groups: int = 8, quant_out: bool = False, config=None):
    """main's grouped MXFP8 decode GEMM with its group-32 E4M3 epilogue (#4815) as
    decode.launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950 launches it, its JIT launch replaced by warmup()
    (compile only) and its split-K scratch and counter check CPU stand-ins: A [M, groups, K], the stacked weight
    [groups * N, K] (always read preshuffled), the config _choose_grouped_quant_config picks for the row's bucket or
    ``config`` (mxfp8_decode's 8 ints). The launch always quantizes, so --quant-out is required."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as dec
    if not quant_out:
        raise SystemExit("compile_check.py --kernel mxfp8_grouped on main's grouped decode GEMM "
                         "(launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950) needs --quant-out: it always quantizes")
    chosen = tuple(config) if config else dec._choose_grouped_quant_config(m, groups, n, k)
    if chosen is None:
        raise SystemExit(f"compile_check.py --kernel mxfp8_grouped: this tree's _choose_grouped_quant_config has no "
                         f"config for M={m} G={groups} N={n} K={k} (give --config)")
    compiled = {}
    a = torch.empty((m, groups, k), dtype=torch.float8_e4m3fn)
    a_s = torch.empty((m, groups * k // 32), dtype=torch.uint8)
    b = torch.empty((groups * n, k), dtype=torch.float8_e4m3fn)
    b_s = torch.empty((groups * n, k // 32), dtype=torch.uint8)
    counters = torch.zeros(1 << 16, dtype=torch.int32)
    saved = (dec.gluon_mm_mxfp8_decode_gfx950, dec._get_partial_scratch, dec.check_splitk_counters)
    dec.gluon_mm_mxfp8_decode_gfx950 = _WarmupLaunch(saved[0], compiled, "decode")
    dec._get_partial_scratch = lambda device, numel: torch.empty((numel,), dtype=torch.float32)
    dec.check_splitk_counters = lambda *args: None
    t0 = time.time()
    try:
        dec.launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(a, a_s, b, b_s, counters, chosen)
    finally:
        dec.gluon_mm_mxfp8_decode_gfx950, dec._get_partial_scratch, dec.check_splitk_counters = saved
    k_, grid, _ = compiled["decode"]
    asm, info = _listing_info(k_)
    return asm, {"kernel": "mxfp8_grouped", "mnk": f"{m},{n},{k}", "groups": groups, "quant_out": True,
                 "b_preshuffled": True, "path": "decode_quant", "config": ",".join(map(str, chosen)),
                 "grid": grid[0], "compile_s": round(time.time() - t0, 1), **info}


def _compile_mxfp8_grouped(m: int, n: int, k: int, groups: int = 8, quant_out: bool = False, config=None,
                           b_preshuffled: bool = False):
    """The grouped GEMM of DeepSeek V4.1's wo_a as grouped._launch_grouped launches it (the launcher's device checks
    skipped: CPU tensors), its JIT launches replaced by warmup(): the decode kernel (``GROUP_N``, ``QUANT_OUT`` with
    quant_out) up to its row limit, else mxfp8_large's kernel (``GROUP_N``); the separate quantize after a
    large-tile launch is not compiled. ``config`` (mxfp8_decode's 8 ints) replaces grouped_decode_config's tile.
    ``b_preshuffled``: the stacked weight preshuffled (grouped._launch_grouped's b_preshuffled)."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as dec
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import grouped as grp
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm
    pre = {}
    if b_preshuffled:
        _require_preshuffle(grp._launch_grouped, "grouped._launch_grouped")
        pre = {"b_preshuffled": True}
    # A preshuffled weight takes the tile table's own entries where the tree has them.
    own = b_preshuffled and "b_preshuffled" in inspect.signature(grp.grouped_decode_config).parameters
    chosen = tuple(config) if config else grp.grouped_decode_config(m, groups, n, k, *([True] if own else []))
    compiled = {}
    x = torch.empty((m, groups, k), dtype=torch.float8_e4m3fn)
    x_s = torch.empty((m, groups, k // 32), dtype=torch.uint8)
    b = torch.empty((groups * n, k), dtype=torch.float8_e4m3fn)
    b_s = torch.empty((groups * n, k // 32), dtype=torch.uint8)
    out = torch.empty((m, groups * n), dtype=torch.float8_e4m3fn if quant_out else torch.bfloat16)
    out_s = torch.empty((m, groups * n // 32), dtype=torch.uint8) if quant_out else None

    class _NoLaunch:  # the separate quantize after a large-tile launch: not part of this compile
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    saved = (dec.gluon_mm_mxfp8_decode_gfx950, mm.gluon_mm_mxfp8_gfx950, grp.grouped_decode_config,
             grp._quantization)
    dec.gluon_mm_mxfp8_decode_gfx950 = _WarmupLaunch(saved[0], compiled, "decode")
    mm.gluon_mm_mxfp8_gfx950 = _WarmupLaunch(saved[1], compiled, "large_tile")
    grp.grouped_decode_config = lambda *args: chosen
    grp._quantization = type("_Q", (), {"_GROUPS_PER_CTA": 256, "_NUM_WARPS": 4,
                                        "gluon_quantize_fp8_group32_ue8m0_gfx950": _NoLaunch()})
    t0 = time.time()
    try:
        grp._launch_grouped(x, x_s, b, b_s, out, out_s, **pre)
    finally:
        (dec.gluon_mm_mxfp8_decode_gfx950, mm.gluon_mm_mxfp8_gfx950, grp.grouped_decode_config,
         grp._quantization) = saved
    path = "decode" if chosen is not None else "large_tile"
    k_, grid, _ = compiled[path]
    asm, info = _listing_info(k_)
    return asm, {"kernel": "mxfp8_grouped", "mnk": f"{m},{n},{k}", "groups": groups, "quant_out": quant_out,
                 **({"b_preshuffled": True} if b_preshuffled else {}),
                 "path": path, "config": ",".join(map(str, chosen)) if chosen is not None else "256,256,splits=1",
                 "grid": grid[0], "compile_s": round(time.time() - t0, 1), **info}


def _compile_dsv41_selected(rows: int = 768, heads: int = 64, rope: bool = True, has_global: bool = True,
                            waves: bool = False, persistent: bool = False, fp8: bool = False,
                            query_rope: bool = False, kv_e4m3: bool = False, out_group32: bool = False):
    """The selected attention as its launcher launches it, with every JIT launch replaced by warmup() (compile
    only) and the launcher's CUDA-device check bypassed: CPU tensors of the decode shape (128 SWA + 512 global
    slots a row, page-planar caches of 16 pages). Reports the main kernel (the split reduce, when the shape
    launches one, is compiled too but not reported). ``waves``: launch with waves=True, i.e. the eight-wave kernel of
    selected_waves.py where the launcher's plan admits the shape. The eight-wave kernel is compile-only wherever the
    tree has it, so a launch TokenSpeed's switch (TOKENSPEED_DSV41_SELECTED_WAVES=1) sends there compiles too; the
    reported name says which kernel ran. ``persistent`` (with ``waves``): launch with persistent=True too, the
    eight-wave kernel's persistent work-list mode where the tree has it (the reported name says whether it ran).
    ``fp8`` (with ``waves``): launch with fp8=True, the FP8 operand mode. ``query_rope``: launch with query_cos_sin,
    the query's RoPE in the kernel's prologue. ``kv_e4m3``: both caches hold 512-byte E4M3 rows at unit scale
    (TOKENSPEED_DSV41_KV_E4M3=1's format), which a tree with that format reads in the eight-wave kernel's FP8 mode in
    place. ``out_group32``: launch with out_group32 (E4M3 codes [rows, heads x 512] and UE8M0 bytes [rows, heads x
    16]), the FP8 mode's group-32 output epilogue (the FP8 wo_a's input) where the tree's launcher takes it; on a
    launcher that takes main's ``out_scales`` instead, ``out`` as E4M3 codes [rows, heads, 512] and ``out_scales``
    as the bytes (the eight-wave kernel's OUT_GROUP32 epilogue over E4M3 rows where the tree has it). A tree
    whose launcher takes no ``waves`` keyword chooses the eight-wave kernel by the E4M3 rows alone: ``waves`` then
    passes nothing with ``kv_e4m3`` and is refused without it."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected as sel
    modules = [sel]
    try:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected_waves as selw
        modules.append(selw)
    except ImportError as e:
        if waves:
            raise SystemExit(f"compile_check.py --waves needs a TokenSpeed with selected_waves.py: {e}")
    compiled = {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __init__(self, kernel, key):
            self.kernel, self.key = kernel, key

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled[self.key] = (self.kernel.warmup(*args, grid=grid, **kwargs), grid)
            return launch

    class _Cpu(torch.Tensor):  # is_cuda for the launcher's device check only
        @property
        def is_cuda(self):
            return True

    def cpu(t):
        return t.as_subclass(_Cpu)

    # a launcher without the waves keyword runs the eight-wave kernel exactly over E4M3 rows (the rows choose it)
    by_rows = "waves" not in inspect.signature(sel.launch_gluon_dsv41_selected_attention_gfx950).parameters
    # each switch set needs its tree to have it: refused with the reason, in this order, before anything compiles
    for lacking, why in (
            (waves and by_rows and not kv_e4m3,
             "--waves needs --kv-e4m3 on a TokenSpeed whose launcher chooses the eight-wave kernel by the E4M3 rows "
             "(no waves keyword)"),
            (kv_e4m3 and getattr(sel, "_E4M3_ROW_BYTES", None) != 512,
             "--kv-e4m3 needs a TokenSpeed whose selected.py reads 512-byte E4M3 cache rows (_E4M3_ROW_BYTES)"),
            (fp8 and not hasattr(sel, "use_selected_fp8"),
             "--fp8 needs a TokenSpeed whose selected.py has use_selected_fp8"),
            (query_rope and "query_cos_sin" not in inspect.signature(
                sel.launch_gluon_dsv41_selected_attention_gfx950).parameters,
             "--query-rope needs a TokenSpeed whose selected-attention launcher takes query_cos_sin"),
            (out_group32 and not {"out_group32", "out_scales"} & set(inspect.signature(
                sel.launch_gluon_dsv41_selected_attention_gfx950).parameters),
             "--out-group32 needs a TokenSpeed whose selected-attention launcher takes out_group32 or out_scales"),
            (persistent and not hasattr(sel, "use_selected_persistent"),
             "--persistent needs a TokenSpeed whose selected.py has use_selected_persistent (the eight-wave kernel's "
             "persistent mode)")):
        if lacking:
            raise SystemExit("compile_check.py " + why)
    q = cpu(torch.zeros((rows, heads, 512), dtype=torch.bfloat16))
    swa_width, global_width = (512, 512) if kv_e4m3 else (528, 288)
    swa = cpu(torch.zeros((16, 64, swa_width), dtype=torch.uint8))
    glob = cpu(torch.zeros((16, 64, global_width), dtype=torch.uint8)) if has_global else None
    swa_slots = cpu(torch.zeros((rows, 128), dtype=torch.int32))
    swa_lens = cpu(torch.zeros((rows,), dtype=torch.int32))
    g_slots = cpu(torch.zeros((rows, 512), dtype=torch.int32)) if has_global else None
    g_lens = cpu(torch.zeros((rows,), dtype=torch.int32)) if has_global else None
    sink = cpu(torch.zeros((heads,), dtype=torch.float32))
    positions = cpu(torch.zeros((rows,), dtype=torch.int64)) if rope or query_rope else None
    cos_sin = cpu(torch.zeros((4096, 64), dtype=torch.float32)) if rope else None
    # the launcher's keywords of the switches set (kv_e4m3 is the caches' format above, not a keyword)
    switches = {k: True for k, on in (("waves", waves and not by_rows), ("persistent", persistent), ("fp8", fp8))
                if on}
    if query_rope:
        switches["query_cos_sin"] = cpu(torch.zeros((4096, 64), dtype=torch.float32))
    out = None
    if out_group32 and "out_group32" in inspect.signature(sel.launch_gluon_dsv41_selected_attention_gfx950).parameters:
        switches["out_group32"] = (cpu(torch.zeros((rows, heads * 512), dtype=torch.float8_e4m3fn)),
                                   cpu(torch.zeros((rows, heads * 16), dtype=torch.uint8)))
    elif out_group32:
        # main's MXFP8-output API (out_scales): out holds the E4M3 codes [rows, heads, 512], out_scales the bytes
        out = cpu(torch.zeros((rows, heads, 512), dtype=torch.float8_e4m3fn))
        switches["out_scales"] = cpu(torch.zeros((rows, heads * 16), dtype=torch.uint8))
    # the FP8 mode's work list (TOKENSPEED_DSV41_SELECTED_LIST=1 with the FP8 and eight-wave switches) launches a
    # plan kernel, the list kernel and the tail reduce: the list kernel is the main one where the tree has it; the
    # FP8 mode's row loop (TOKENSPEED_DSV41_SELECTED_FP8_LOOP=1 with the FP8 and eight-wave switches) is the main
    # kernel where the tree has it and the launch takes it
    names = ["gluon_dsv41_selected_attention_list_gfx950", "gluon_dsv41_selected_attention_loop_gfx950",
             "gluon_dsv41_selected_attention_persistent_gfx950",
             "gluon_dsv41_selected_attention_waves_gfx950",
             "gluon_dsv41_selected_attention_gfx950", "gluon_dsv41_selected_attention_reduce_gfx950",
             "gluon_dsv41_selected_attention_waves_reduce_gfx950",
             "gluon_dsv41_selected_attention_tail_reduce_gfx950", "gluon_dsv41_selected_attention_plan_gfx950"]
    saved = {}
    for m in modules:
        for n in names:
            if hasattr(m, n):
                saved[(m, n)] = getattr(m, n)
                setattr(m, n, _Warmup(saved[(m, n)], n))
    # the separate query RoPE a launch may run before the kernel (the launcher's rope_inplace, where the tree has one)
    # is not compiled here: it returns its input
    if callable(getattr(sel, "rope_inplace", None)):
        saved[(sel, "rope_inplace")] = sel.rope_inplace
        sel.rope_inplace = lambda values, *args, **kwargs: values
    # a launcher that keeps a device constant in the scratch region (main's zero row, tokenspeed_kernel_amd._scratch
    # .device_constant since upstream #4986) gets the factory's CPU tensor: the region needs a device
    scratch = getattr(sel, "_scratch", None)
    if scratch is not None and hasattr(scratch, "device_constant"):
        saved[(scratch, "device_constant")] = scratch.device_constant
        scratch.device_constant = lambda key, device, factory: factory()
    t0 = time.time()
    try:
        sel.launch_gluon_dsv41_selected_attention_gfx950(
            q, swa, swa_slots, swa_lens, glob, g_slots, g_lens, sink, 512 ** -0.5, out, 256, None, None, None,
            rope_positions=positions, rope_cos_sin=cos_sin, **switches)
    finally:
        for (m, n), k in saved.items():
            setattr(m, n, k)
    main = next(n for n in names if n in compiled and "reduce" not in n and "plan" not in n)
    k_, grid = compiled[main]
    asm = k_.asm["amdgcn"]
    res = _resources(asm)
    return asm, {"kernel": "dsv41_selected", "name": main, "rows": rows, "heads": heads, "rope": rope,
                 "global": has_global, **({"fp8": True} if fp8 else {}),
                 **({"query_rope": True} if query_rope else {}), **({"kv": "e4m3"} if kv_e4m3 else {}),
                 **({"out_group32": True} if out_group32 else {}),
                 "grid": "x".join(map(str, grid)),
                 "compile_s": round(time.time() - t0, 1),
                 **{k: res[k] for k in ("vgprs", "agprs", "total_vgprs", "sgprs", "vgpr_spill", "sgpr_spill",
                                        "scratch_bytes", "occupancy_waves_per_simd")},
                 "lds_bytes": getattr(k_.metadata, "shared", None), "instructions": len(instructions(asm)),
                 "mfma": sum(1 for i in instructions(asm) if i.startswith("v_mfma"))}


def fp8_prefill_names(fp):
    """(JIT kernel, launcher) names of the E4M3 workspace's FP8-dot prefill in its module ``fp``: the campaign
    branches' gluon_dsv41_dense_prefill_fp8_kernel launched by gluon_dsv41_dense_prefill_fp8_gfx950, or upstream
    #5091's gluon_dsv41_dense_prefill_fp8_gfx950 launched by launch_gluon_dsv41_dense_prefill_fp8_gfx950."""
    if hasattr(fp, "gluon_dsv41_dense_prefill_fp8_kernel"):
        return "gluon_dsv41_dense_prefill_fp8_kernel", "gluon_dsv41_dense_prefill_fp8_gfx950"
    return "gluon_dsv41_dense_prefill_fp8_gfx950", "launch_gluon_dsv41_dense_prefill_fp8_gfx950"


def dense_prefill_kernels():
    """The dense-workspace prefill attention's launcher and its three JIT kernels as (module, name) pairs:
    attention/dsv41/dense_prefill.py and dense_prefill_sparse.py, or in a tree before upstream #4211 (072033cca,
    which renamed them) the legacy attention/dsv4/prefill.py and sparse_prefill.py (launch_gluon_dsv4_prefill_gfx950,
    gluon_dsv4_prefill_gfx950, gluon_dsv4_prefill_sparse_k64_gfx950 / _k32_), the campaign branch's names."""
    try:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill as dp
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_sparse as sp
    except ImportError as error:  # no dsv41 package, or one without dense_prefill ("cannot import name")
        if not (error.name or "").startswith("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41"):
            raise
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv4 import prefill as dp
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv4 import sparse_prefill as sp
        return dp.launch_gluon_dsv4_prefill_gfx950, [
            (dp, "gluon_dsv4_prefill_gfx950"), (sp, "gluon_dsv4_prefill_sparse_k64_gfx950"),
            (sp, "gluon_dsv4_prefill_sparse_k32_gfx950")]
    names = [(dp, "gluon_dsv41_dense_prefill_gfx950"), (sp, "gluon_dsv41_dense_prefill_sparse_k64_gfx950"),
             (sp, "gluon_dsv41_dense_prefill_sparse_k32_gfx950")]
    try:  # the opt-in E4M3 workspace's FP8-dot kernel, where the tree has it
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8 as fp
        names.append((fp, fp8_prefill_names(fp)[0]))
    except ImportError as error:
        if not (error.name or "").startswith("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41"):
            raise
    return dp.launch_gluon_dsv41_dense_prefill_gfx950, names


INDEX_SELECT_PATHS = ("auto", "radix", "two-pass")
RADIX_FORCE_RULE = ("--index-path on a tree whose radix_select_kernel takes force (the radix select serves only the "
                    "two-level consumer select, by rule; no _RADIX_MODE): radix compiles "
                    "_launch_radix_select(logits, candidates, limits, rows, lengths, topk, topk, force=True) where "
                    "radix_select_kernel(rows, width, topk, candidates, force=True) names a kernel, else the launcher's "
                    "select; two-pass and auto compile launch_gluon_dsv41_index_topk_select_gfx950. A tree with "
                    "_RADIX_MODE sets it for the launch (radix '1', two-pass '0', auto its own value) and restores it")
# MI355X's compute units: what a launcher that sizes its grid by the device's CUs reads (main's _cu_count).
CU_COUNT = 256


def _compile_dsv41_index_select(rows: int = 8192, width: int = 12288, topk: int = 512, candidates: bool = False,
                                limits: bool = True, path: str = "auto"):
    """The gfx950 DeepSeek V4.1 indexer's row select as launch_gluon_dsv41_index_topk_select_gfx950 launches it
    (attention/dsv41/indexer.py), every JIT launch replaced by warmup() (compile only): FP32 logits [rows, width],
    int32 rows [rows, topk] and lengths, with ``candidates`` int32 candidate blocks [rows, width / 8] (a consumer
    layer's call), with ``limits`` int32 live widths [rows] (a full layer's call). ``path``: the tree's own route
    ("auto"), or the register-resident radix select ("radix", TOKENSPEED_DSV41_RADIX_SELECT=1) or the two-pass
    select ("two-pass", =0) where the tree has the radix select; on a tree whose radix select takes ``force``
    instead of a mode (RADIX_FORCE_RULE) "radix" launches it forced where the keys fit. Reports the one kernel the
    launch compiles (a split call's chunk select, the first one launched, for rows past 64K columns)."""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer as mod
    has_radix = hasattr(mod, "gluon_dsv41_index_topk_radix_gfx950")
    if path != "auto" and not has_radix:
        raise SystemExit(f"compile_check.py --index-path {path} needs a TokenSpeed with the radix select "
                         "(indexer.py gluon_dsv41_index_topk_radix_gfx950)")
    names = ["gluon_dsv41_index_topk_select_gfx950", "_select_gather_gfx950"]
    if has_radix:
        names += [n for n in ("gluon_dsv41_index_topk_radix_gfx950", "gluon_dsv41_index_topk_radix_lds_gfx950")
                  if hasattr(mod, n)]
    compiled = {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __init__(self, kernel, key):
            self.kernel, self.key = kernel, key

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled.setdefault(self.key, (self.kernel.warmup(*args, grid=grid, **kwargs), grid))
            return launch

    class _Cpu(torch.Tensor):  # is_cuda for the launcher's device check only
        @property
        def is_cuda(self):
            return True

    def cpu(t):
        return t.as_subclass(_Cpu)

    logits = cpu(torch.zeros((rows, width), dtype=torch.float32))
    blocks = cpu(torch.zeros((rows, -(-width // 8)), dtype=torch.int32)) if candidates else None
    live = cpu(torch.full((rows,), width, dtype=torch.int32)) if limits else None
    out = cpu(torch.zeros((rows, topk), dtype=torch.int32))
    lens = cpu(torch.zeros((rows,), dtype=torch.int32))
    saved = {n: getattr(mod, n) for n in names}
    # main's launcher sizes a split select by the device's CUs (select_parts_gfx950 -> _cu_count): MI355X's.
    if hasattr(mod, "_cu_count"):
        saved["_cu_count"] = mod._cu_count
    # RADIX_FORCE_RULE: a radix select forced by argument (no _RADIX_MODE to set) or chosen by the module's mode
    forced = has_radix and "force" in inspect.signature(mod.radix_select_kernel).parameters
    by_mode = has_radix and not forced
    mode = getattr(mod, "_RADIX_MODE", None)
    for n in names:
        setattr(mod, n, _Warmup(saved[n], n))
    if "_cu_count" in saved:
        mod._cu_count = lambda device: CU_COUNT
    if by_mode:
        mod._RADIX_MODE = {"auto": mode, "radix": "1", "two-pass": "0"}[path]
    t0 = time.time()
    try:
        if forced and path == "radix" and mod.radix_select_kernel(rows, width, topk, candidates, force=True):
            mod._launch_radix_select(logits, blocks, live, out, lens, topk, topk, force=True)
        else:
            mod.launch_gluon_dsv41_index_topk_select_gfx950(logits, blocks, live, topk, out, lens)
    finally:
        for n, k in saved.items():
            setattr(mod, n, k)
        if by_mode:
            mod._RADIX_MODE = mode
    name, (k_, grid) = next(iter(compiled.items()))
    asm = k_.asm["amdgcn"]
    return asm, {"kernel": "dsv41_index_select", "name": name, "rows": rows, "width": width, "topk": topk,
                 "candidates": candidates, "limits": limits, "path": path, "grid": "x".join(map(str, grid)),
                 "num_warps": getattr(k_.metadata, "num_warps", None), "compile_s": round(time.time() - t0, 1),
                 **_resources(asm), "shared_bytes": getattr(k_.metadata, "shared", None),
                 "instructions": len(instructions(asm))}


def _compile_dsv41_codec(name: str, rows: int = 444):
    """The DeepSeek V4.1 cache codec's Triton kernels as the portable ops launch them on main's served path
    (tokenspeed_kernel/ops/attention/dsv41/triton.py), each launch made a compile (JITFunction.warmup at its grid) and
    the codec's device check bypassed, with CPU tensors: ``q_norm_swa`` the decode's fused q-latent norm and SWA insert
    (triton_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter: ``rows`` rows of 1,280, V4.1 SWA rows), ``swa_rope_scatter``
    the prefill's SWA insert (V4.1 rows, the BF16 workspace copy), ``pack_global`` / ``pack_swa`` cache_scatter's pack
    of V4.1 global / SWA rows, ``gather_swa`` / ``gather_global`` cache_gather of V4.1 rows into BF16 (the vectorized
    kernels), ``gather_global_fp8`` into E4M3 (the FP8 prefill workspace's history, where the tree has it) and
    ``gather_swa_f32`` into FP32 (the byte-wise kernel). Reports the kernel the launch compiled."""
    import torch
    from tokenspeed_kernel.ops.attention.dsv41 import triton as T

    compiled = []

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled.append((self.kernel.warmup(*args, grid=grid, **kwargs), grid))
            return launch

    # the launched kernels only (a JIT helper they call stays a JIT function)
    launched = ("_rmsnorm_fp8_group32_swa_insert", "_swa_rope_insert", "_pack_kernel", "_gather_kernel",
                "_gather_fp4_u32_kernel", "_gather_swa_u32_kernel")
    jits = {n: getattr(T, n) for n in launched if hasattr(T, n)}
    Q = T.quantization_triton
    saved = dict(jits, _same_device=T._same_device)
    saved_buffers = Q.rmsnorm_fp8_group32_buffers
    for n, k in jits.items():
        setattr(T, n, _Warmup(k))
    T._same_device = lambda *args, **kwargs: None

    def buffers(x, weight, eps, scale_layout, return_normalized):  # the canonical layout's, on the CPU
        m, k = x.shape
        return Q.RmsnormFp8Group32Buffers(None, torch.empty((m, k), dtype=torch.float8_e4m3fn),
                                          torch.empty((m, k // 32), dtype=torch.uint8), m, 0)
    Q.rmsnorm_fp8_group32_buffers = buffers
    pages = -(-rows // 64) + 1
    slots = torch.arange(64, 64 + rows, dtype=torch.int64)
    swa_cache = torch.zeros((pages, 64, 528), dtype=torch.uint8)
    global_cache = torch.zeros((pages, 64, 288), dtype=torch.uint8)
    values = torch.zeros((rows, 512), dtype=torch.bfloat16)
    positions = torch.zeros((rows,), dtype=torch.int64)
    cos_sin = torch.zeros((65536, 64), dtype=torch.float32)
    t0 = time.time()
    try:
        if name == "q_norm_swa":
            T.triton_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter(
                torch.zeros((rows, 1280), dtype=torch.bfloat16), torch.ones(1280, dtype=torch.bfloat16), 1e-6,
                "canonical", False, values, positions, cos_sin, swa_cache, slots, "swa",
                torch.ones(512, dtype=torch.bfloat16), 1e-6)
        elif name == "swa_rope_scatter":
            T.triton_dsv41_swa_rope_scatter(values, positions, cos_sin, swa_cache, slots, "swa",
                                            torch.empty_like(values), torch.ones(512, dtype=torch.bfloat16), 1e-6)
        elif name in ("pack_global", "pack_swa"):
            fmt = name.removeprefix("pack_")
            T._pack(values, global_cache if fmt == "global" else swa_cache, slots, fmt)
        else:
            fmt, dtype = {"gather_swa": ("swa", torch.bfloat16), "gather_global": ("global", torch.bfloat16),
                          "gather_global_fp8": ("global", torch.float8_e4m3fn),
                          "gather_swa_f32": ("swa", torch.float32)}[name]
            cache = global_cache if fmt == "global" else swa_cache
            T._gather(cache, slots, fmt, torch.empty((rows, 512), dtype=dtype))
    except ValueError as error:
        raise SystemExit(f"compile_check.py --kernel dsv41_codec_{name}: this tree refuses the launch: {error}")
    finally:
        for n, k in saved.items():
            setattr(T, n, k)
        Q.rmsnorm_fp8_group32_buffers = saved_buffers
    if not compiled:
        raise SystemExit(f"compile_check.py --kernel dsv41_codec_{name}: the launch compiled no kernel")
    k_, grid = compiled[-1]
    asm = k_.asm["amdgcn"]
    res = _resources(asm)
    return asm, {"kernel": f"dsv41_codec_{name}", "name": k_.name, "rows": rows,
                 "grid": "x".join(map(str, grid)), "compile_s": round(time.time() - t0, 1),
                 **{k: res[k] for k in ("vgprs", "agprs", "total_vgprs", "sgprs", "vgpr_spill", "sgpr_spill",
                                        "scratch_bytes", "occupancy_waves_per_simd")},
                 "lds_bytes": getattr(k_.metadata, "shared", None), "instructions": len(instructions(asm))}


def _compile_dsv41_index_qpack(rows: int = 8192, **_):
    """The gfx950 indexer's query pack as the scorer's call launches it: the folded RoPE and pack
    (tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py rope_pack_index_q, _rope_pack_index_queries) where
    the tree has it, else the pack alone (_pack_index_q, _pack_index_queries_padded); BF16 q [rows, 32, 128],
    weights [rows, 32], int64 positions and an FP32 [65536, 64] RoPE table, compile only."""
    import torch
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as mod
    folded = hasattr(mod, "_rope_pack_index_queries")
    name = "_rope_pack_index_queries" if folded else "_pack_index_queries_padded"
    jit = getattr(mod, name)
    compiled = {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled["k"] = (jit.warmup(*args, grid=grid, **kwargs), grid)
            return launch

    class _Cpu(torch.Tensor):  # is_cuda for the launcher's device check only
        @property
        def is_cuda(self):
            return True

    q = torch.zeros((rows, 32, 128), dtype=torch.bfloat16).as_subclass(_Cpu)
    w = torch.zeros((rows, 32), dtype=torch.bfloat16).as_subclass(_Cpu)
    setattr(mod, name, _Warmup())
    t0 = time.time()
    try:
        if folded:
            mod.rope_pack_index_q(q, torch.zeros(rows, dtype=torch.int64), torch.zeros((65536, 64)), w, 0.0156)
        elif "rope" in inspect.signature(mod._pack_index_q).parameters:
            # main (#4227): _pack_index_q(q, weights, zero, rope[, packed_starts]); a rotated query.
            mod._pack_index_q(q, w, None, None)
        else:
            mod._pack_index_q(q, w)
    finally:
        setattr(mod, name, jit)
    k, grid = compiled["k"]
    asm = k.asm["amdgcn"]
    return asm, {"kernel": "dsv41_index_qpack", "name": name, "rows": rows, "grid": "x".join(map(str, grid)),
                 "num_warps": getattr(k.metadata, "num_warps", None), "compile_s": round(time.time() - t0, 1),
                 **_resources(asm), "shared_bytes": getattr(k.metadata, "shared", None),
                 "instructions": len(instructions(asm))}


def _compile_dsv41_dense_prefill(rows: int = 2560, heads: int = 64, width: int = 640, kv_rows: int = 4096,
                                 kv_fp8: bool = False, qo_rope: bool = False, out_group32: bool = False):
    """The dense-workspace prefill attention as its launcher launches it, every JIT launch replaced by warmup()
    (compile only), with CPU tensors the launcher's device checks see as device tensors: q [rows, heads, 512], a
    ``kv_rows``-row BF16 workspace (zero pages, not touched), int32 indices [rows, width], full lengths and the
    output. Reports the one kernel the launcher picks (the 16-head-group kernel, or the sparse K64/K32 kernel for
    64/128 heads and widths above 128). ``kv_fp8``: an E4M3 workspace, the FP8-dot kernel's call; ``qo_rope``
    (with it): that kernel's fused-RoPE launch (positions, query and output tables); ``out_group32`` (with it): that
    kernel's group-32 E4M3 / UE8M0 output epilogue (its out_group32), where the tree has it."""
    import torch
    launch, names = dense_prefill_kernels()
    fp8 = [m for m, n in names if m.__name__.endswith(".dense_prefill_fp8")]
    if kv_fp8 and not fp8:
        raise SystemExit("compile_check.py --kv-fp8 needs a TokenSpeed with attention/dsv41/dense_prefill_fp8.py")
    if kv_fp8 and fp8_prefill_names(fp8[0])[1].startswith("launch_"):
        # upstream #5091's FP8 prefill is its own registration: its launcher, not the BF16 one, takes the workspace
        launch = getattr(fp8[0], fp8_prefill_names(fp8[0])[1])
    compiled = {}

    class _Warmup:  # kernel[grid](...) -> kernel.warmup(..., grid=grid)
        def __init__(self, kernel, key):
            self.kernel, self.key = kernel, key

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled[self.key] = (self.kernel.warmup(*args, grid=grid, **kwargs), grid)
            return launch

    class _Cpu(torch.Tensor):  # is_cuda for the launcher's device check only
        @property
        def is_cuda(self):
            return True

    def cpu(t):
        return t.as_subclass(_Cpu)

    q = cpu(torch.zeros((rows, heads, 512), dtype=torch.bfloat16))
    kv = cpu(torch.zeros((kv_rows, 512), dtype=torch.float8_e4m3fn if kv_fp8 else torch.bfloat16))
    indices = cpu(torch.zeros((rows, width), dtype=torch.int32))
    lens = cpu(torch.full((rows,), width, dtype=torch.int32))
    sink = cpu(torch.zeros((heads,), dtype=torch.float32))
    saved = {}
    for m, n in names:
        saved[(m, n)] = getattr(m, n)
        setattr(m, n, _Warmup(saved[(m, n)], n))
    # a launcher that keeps its zero row in the scratch region (tokenspeed_kernel_amd._scratch.device_constant)
    # gets the factory's CPU tensor: the region needs a device
    for m in {m for m, _ in names}:
        scratch = getattr(m, "_scratch", None)
        if scratch is not None and hasattr(scratch, "device_constant") and (scratch, "device_constant") not in saved:
            saved[(scratch, "device_constant")] = scratch.device_constant
            scratch.device_constant = lambda key, device, factory: factory()
    t0 = time.time()
    try:
        if qo_rope or out_group32:
            fp = fp8[0]
            fp_launch = getattr(fp, fp8_prefill_names(fp)[1])
            params = inspect.signature(fp_launch).parameters
            if qo_rope and "rotate_output" not in params:
                raise SystemExit("compile_check.py --qo-rope needs a TokenSpeed whose FP8 prefill takes rotate_query "
                                 "and rotate_output")
            if out_group32 and "out_group32" not in params:
                raise SystemExit("compile_check.py --out-group32 needs a TokenSpeed whose FP8 prefill takes "
                                 "out_group32")
            group32 = ({"out_group32": (cpu(torch.zeros((rows, heads * 512), dtype=torch.float8_e4m3fn)),
                                        cpu(torch.zeros((rows, heads * 16), dtype=torch.uint8)))}
                       if out_group32 else {})
            rope = ({"positions": cpu(torch.zeros((rows,), dtype=torch.int64)),
                     "cos_sin": cpu(torch.zeros((4096, 64), dtype=torch.float32)), "rotate_query": True,
                     "rotate_output": True} if qo_rope else {})
            fp_launch(
                q, kv, indices, lens, sink, 512 ** -0.5, None if out_group32 else cpu(torch.empty_like(q)),
                **rope, **group32)
        else:
            launch(q, kv, indices, lens, sink, 512 ** -0.5, cpu(torch.empty_like(q)))
    finally:
        for (m, n), k in saved.items():
            setattr(m, n, k)
    (name, (k_, grid)), = compiled.items()
    asm = k_.asm["amdgcn"]
    res = _resources(asm)
    return asm, {"kernel": "dsv41_dense_prefill", "name": name, "rows": rows, "heads": heads, "width": width,
                 "kv_rows": kv_rows, "kv_dtype": "fp8" if kv_fp8 else "bf16",
                 **({"qo_rope": True} if qo_rope else {}), **({"out_group32": True} if out_group32 else {}),
                 "grid": "x".join(map(str, grid)),
                 "compile_s": round(time.time() - t0, 1),
                 **{k: res[k] for k in ("vgprs", "agprs", "total_vgprs", "sgprs", "vgpr_spill", "sgpr_spill",
                                        "scratch_bytes", "occupancy_waves_per_simd")},
                 "lds_bytes": getattr(k_.metadata, "shared", None), "instructions": len(instructions(asm)),
                 "mfma": sum(1 for i in instructions(asm) if i.startswith("v_mfma"))}


_LOAD = re.compile(r"^(buffer|global|flat|scratch)_load_(lds_)?(ubyte|sbyte|ushort|sshort|short_d16\w*|dwordx4|dwordx3|dwordx2|dword|b128|b96|b64|b32|u8|i8|u16|i16)")
_WIDTH = {"ubyte": 1, "sbyte": 1, "u8": 1, "i8": 1, "ushort": 2, "sshort": 2, "u16": 2, "i16": 2, "dword": 4,
          "b32": 4, "dwordx2": 8, "b64": 8, "dwordx3": 12, "b96": 12, "dwordx4": 16, "b128": 16}


def _mix(ops: list[str]) -> dict:
    """The instruction mix of a list of instruction lines (``instructions()``'s)."""
    loads, bytes_lane, stores = {}, 0, 0
    waitcnt = vmcnt = vmcnt0 = mfma = mfma_scaled = readlane = writelane = acc_r = acc_w = nop = 0
    firstlane = waterfall = valu = salu = 0
    prev = ""
    kinds = []
    for line in ops:
        op = line.split()[0]
        kinds.append("m" if op.startswith("v_mfma") else "s" if op.startswith("scratch_") else "")
        m = _LOAD.match(op)
        if m:
            # A load right after s_and_saveexec is a waterfall loop's body (a load separated from it by
            # another instruction is not counted): its buffer resource (or other
            # scalar operand) was not provably uniform, so the wave loops over its distinct values.
            waterfall += prev.startswith("s_and_saveexec")
            kind = f"{m.group(1)}_load_{m.group(2) or ''}{m.group(3)}"
            loads[kind] = loads.get(kind, 0) + 1
            width = m.group(3)
            bytes_lane += _WIDTH.get(width, 2 if width.startswith("short") else 0)
        elif re.match(r"^(buffer|global|flat|scratch)_store", op):
            stores += 1
        elif op == "s_waitcnt":
            waitcnt += 1
            if "vmcnt(" in line:
                vmcnt += 1
                vmcnt0 += "vmcnt(0)" in line
        elif op.startswith("v_mfma"):
            mfma += 1
            mfma_scaled += op.startswith("v_mfma_scale")
        elif op == "v_readlane_b32":
            readlane += 1
        elif op == "v_writelane_b32":
            writelane += 1
        elif op.startswith("v_accvgpr_read"):
            acc_r += 1
        elif op.startswith("v_accvgpr_write"):
            acc_w += 1
        elif op == "s_nop":
            nop += 1
        if op == "v_readfirstlane_b32":
            firstlane += 1
        if op.startswith("v_") and not op.startswith("v_mfma"):
            valu += 1
        elif op.startswith("s_") and not op.startswith(("s_load", "s_buffer_load", "s_store", "s_waitcnt", "s_nop")):
            salu += 1
        prev = op
    return {"instructions": len(ops), "loads": dict(sorted(loads.items())), "load_instructions": sum(loads.values()),
            "load_bytes_per_lane": bytes_lane, "stores": stores, "s_waitcnt": waitcnt, "waitcnt_vmcnt": vmcnt,
            "waitcnt_vmcnt0": vmcnt0, "mfma": mfma, "mfma_scaled": mfma_scaled,
            "load_bytes_per_lane_per_mfma": round(bytes_lane / mfma, 1) if mfma else None,
            "waterfall_loads": waterfall, "v_readfirstlane": firstlane, "valu": valu, "salu": salu,
            "v_readlane": readlane, "v_writelane": writelane, "v_accvgpr_read": acc_r, "v_accvgpr_write": acc_w,
            "s_nop": nop, **_scratch_in_mfma(kinds)}


def _scratch_in_mfma(kinds: list[str], window: int = 16) -> dict:
    """Scratch (spill) instructions, and those inside an MFMA stream: an MFMA among both the ``window`` instructions
    before and the ``window`` after (a spill or reload in a matrix loop's body, not in its setup or epilogue)."""
    mfma = [i for i, k in enumerate(kinds) if k == "m"]
    scratch = [i for i, k in enumerate(kinds) if k == "s"]
    inside = 0
    for i in scratch:
        j = bisect.bisect_left(mfma, i)
        inside += j > 0 and j < len(mfma) and i - mfma[j - 1] <= window and mfma[j] - i <= window
    return {"scratch_ops": len(scratch), "scratch_ops_in_mfma_stream": inside}


def _resources(asm: str) -> dict:
    """The listing's register, spill, scratch, LDS, occupancy and code-size facts: the AMDHSA metadata fields
    through ``_asm_field`` (as ``mxfp8_decode`` reads them), the rest from the compiler's ``;`` comments."""
    def comment(pattern):
        m = re.search(pattern, asm, re.M)
        return int(m.group(1)) if m else None

    def meta(key):
        v = _asm_field(asm, key)
        return int(v) if v.isdigit() else None
    return {"vgprs": comment(r"; NumVgprs: (\d+)"), "agprs": comment(r"; NumAgprs: (\d+)"),
            "total_vgprs": comment(r"; TotalNumVgprs: (\d+)"), "sgprs": meta(".sgpr_count:"),
            "vgpr_spill": meta(".vgpr_spill_count:"), "sgpr_spill": meta(".sgpr_spill_count:"),
            "scratch_bytes": comment(r"; ScratchSize: (\d+)"), "lds_bytes": meta(".group_segment_fixed_size:"),
            "occupancy_waves_per_simd": comment(r"; Occupancy: (\d+)"),
            "code_bytes": comment(r"codeLenInByte = (\d+)")}


LOOP_RULE = ("an innermost loop is the listing's lines from a label the compiler comments '=>This Inner Loop Header' "
             "(on the label's line, or on the comment line right after it when LLVM names the block, '.LBB0_1: ; %loop') "
             "to the last s_cbranch_* or s_branch to that label; its counts are static (one iteration's instructions); "
             "a loop with no branch back to its header after it whose latch LLVM laid out before the header (a label "
             "commented 'in Loop: Header=<the header's block> Depth=' above the header) runs from that latch's label "
             "to the last branch back to the latch after the header; any other such loop is not listed")
PHASE_RULE = ("with exactly one innermost loop (LOOP_RULE), the prologue is the kernel's instructions before the loop's "
              "first line, the epilogue those after its last (every path out of the loop and the early returns laid "
              "out after it); counts are static")


def _innermost_loops(asm: str) -> list[tuple[str, int, int]]:
    """LOOP_RULE: (header label, first line, last line) of each innermost loop of the listing."""
    lines = asm.splitlines()
    out = []
    label_rx = r"^(\.?[A-Za-z0-9_$.]+):"
    for i, raw in enumerate(lines):
        if "Inner Loop Header" not in raw:
            continue
        m, start = re.match(label_rx, raw), i
        if not m and i and raw.lstrip().startswith(";"):  # a named block: the header comment on its own line
            m, start = re.match(label_rx, lines[i - 1]), i - 1
        if not m:
            continue
        label = m.group(1)
        ends = [j for j in range(i + 1, len(lines))
                if re.match(rf"^\s+s_(cbranch_\w+|branch)\s+{re.escape(label)}\b", lines[j])]
        if not ends:
            # a latch laid out before the header: its label's comment names the header's block (".LBB0_4" -> BB0_4)
            block = label[2:] if label.startswith(".L") else label
            latch = next((j for j in range(start) if re.match(label_rx, lines[j])
                          and re.search(rf"in Loop: Header={re.escape(block)} Depth=", lines[j])), None)
            if latch is None:
                continue
            latch_label = re.match(label_rx, lines[latch]).group(1)
            ends = [j for j in range(i + 1, len(lines))
                    if re.match(rf"^\s+s_(cbranch_\w+|branch)\s+{re.escape(latch_label)}\b", lines[j])]
            if not ends:
                continue
            start = latch
        out.append((label, start, ends[-1]))
    return out


def _lds_kinds(ops: list[str], prefix: str) -> dict:
    kinds = {}
    for op in ops:
        name = op.split()[0]
        if name.startswith(prefix):
            kinds[name] = kinds.get(name, 0) + 1
    return dict(sorted(kinds.items()))


def loops(asm: str) -> list[dict]:
    """Each innermost loop's ``_mix`` with its label, barrier count, LDS reads by kind and vmcnt wait values."""
    lines = asm.splitlines()
    out = []
    for label, start, end in _innermost_loops(asm):
        ops = instructions("\n".join(lines[start:end + 1]))
        vm = sorted({int(v) for op in ops if op.startswith("s_waitcnt") for v in re.findall(r"vmcnt\((\d+)\)", op)})
        out.append({"label": label, **_mix(ops), "s_barrier": sum(op.split()[0] == "s_barrier" for op in ops),
                    "ds_reads": _lds_kinds(ops, "ds_read"), "vmcnt_values": vm})
    return out


def phases(asm: str) -> dict:
    """PHASE_RULE: ``_mix`` of the prologue, the one innermost loop and the epilogue, each with its s_barrier count
    and LDS accesses by kind. A listing without exactly one innermost loop raises ValueError."""
    spans = _innermost_loops(asm)
    if len(spans) != 1:
        raise ValueError(f"--phases needs exactly one innermost loop, the listing has {len(spans)}")
    (_, start, end), = spans
    lines = asm.splitlines()
    out = {}
    for name, part in (("prologue", lines[:start]), ("loop", lines[start:end + 1]), ("epilogue", lines[end + 1:])):
        ops = instructions("\n".join(part))
        out[name] = {**_mix(ops), "s_barrier": sum(op.split()[0] == "s_barrier" for op in ops),
                     "ds": _lds_kinds(ops, "ds_")}
    return out


def facts(asm: str, regions: list[tuple[str, str]] = (), inherit: str = r"standard\.py|core\.py|_triton") -> dict:
    """``_resources`` of the listing and ``_mix`` of the whole kernel and of each region (see the module doc)."""
    files = {m.group(1): m.group(3) for m in re.finditer(r'^\s*\.file\s+(\d+)\s+"([^"]*)"\s+"([^"]*)"', asm, re.M)}
    files.update({m.group(1): Path(m.group(2)).name
                  for m in re.finditer(r'^\s*\.file\s+(\d+)\s+"([^"]*)"\s*$', asm, re.M)})
    compiled = [(name, re.compile(rx)) for name, rx in regions]
    keep = re.compile(inherit) if inherit else None
    by_region = {name: [] for name, _ in regions}
    current = None
    for raw in asm.splitlines():
        line = raw.split(";")[0].rstrip()
        loc = re.match(r"^\s*\.loc\s+(\d+)\s+(\d+)", line)
        if loc:
            fname = files.get(loc.group(1), "")
            hit = next((name for name, rx in compiled if rx.search(fname)), None)
            if hit is not None:
                current = hit
            elif not (keep and keep.search(fname)):
                current = None
            continue
        if current is not None and re.match(r"^\t[a-z_][a-z0-9_]*", line) and not line.lstrip().startswith("."):
            by_region[current].append(line.strip())
    return {"resources": _resources(asm), "kernel": _mix(instructions(asm)),
            "regions": {name: _mix(ops) for name, ops in by_region.items()}}


GFX950_LDS_BYTES = 160 * 1024
GFX950_VGPRS_A_SIMD_LANE = 512


def flydsl_meta(path: Path) -> list[dict]:
    """The kernels of one FlyDSL JIT cache entry (``<cache>/flydsl-runtime/<entry>/<hash>.pkl``, a pickled
    ``CompiledArtifact``): its zlib-compressed IR holds each kernel's ``gpu.kernel_metadata`` (name, VGPRs, AGPRs,
    SGPRs, spills, LDS and workgroup size). Read with pickletools (no class is loaded); per kernel, the waves a
    workgroup and the workgroups a CU its VGPRs (512 a SIMD lane, waves spread over 4 SIMDs) and LDS (160 KiB) allow."""
    import io
    import pickletools
    import zlib
    out = []
    for op, arg, _ in pickletools.genops(io.BytesIO(path.read_bytes())):
        if not (isinstance(arg, bytes) and arg[:2] in (b"x\x9c", b"x\x01", b"x\xda")):
            continue
        try:
            ir = zlib.decompress(arg).decode("utf-8", "replace")
        except zlib.error:
            continue
        for m in re.finditer(r'#gpu\.kernel_metadata<"([^"]+)".*?metadata = \{([^}]*)\}', ir, re.S):
            fields = dict(re.findall(r"(\w+) = (\d+) : i64", m.group(2)))
            vgprs = int(fields.get("vgpr_count", 0)) + int(fields.get("agpr_count", 0))
            lds = int(fields.get("group_segment_fixed_size", 0))
            threads = int(fields.get("max_flat_workgroup_size", 0))
            waves = -(-threads // 64)
            waves_per_simd = GFX950_VGPRS_A_SIMD_LANE // vgprs if vgprs else None
            by_vgprs = (waves_per_simd * 4 // waves) if waves and waves_per_simd else None
            by_lds = GFX950_LDS_BYTES // lds if lds else None
            out.append({"kernel": m.group(1), "vgprs": int(fields.get("vgpr_count", 0)),
                        "agprs": int(fields.get("agpr_count", 0)), "sgprs": int(fields.get("sgpr_count", 0)),
                        "vgpr_spill": int(fields.get("vgpr_spill_count", 0)),
                        "sgpr_spill": int(fields.get("sgpr_spill_count", 0)),
                        "scratch_bytes": int(fields.get("private_segment_fixed_size", 0)), "lds_bytes": lds,
                        "waves": waves, "occupancy_waves_per_simd": waves_per_simd,
                        "workgroups_per_cu": min(x for x in (by_vgprs, by_lds) if x is not None)
                        if (by_vgprs or by_lds) else None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--ts-src", required=True, type=Path)
    c.add_argument("--kernel", required=True, choices=KERNELS)
    c.add_argument("--profile", default="dsv41_flash", choices=tuple(PROFILES))
    c.add_argument("--asm-out", default=None)
    c.add_argument("--asm-dir", default=None, type=Path,
                   help="petit_launch: write every launch's listing as DIR/<launch name>.s (PETIT_LAUNCH_LISTING_RULE)")
    c.add_argument("--stage1-tile", choices=tuple(STAGE1_TILES),
                   default=None, help="stage1, stage1_n128: the stage-one tile (Kernels' m64, w8): m32 (default), "
                   "m64w4 or m64w8")
    c.add_argument("--pipelined-dispatch", action="store_true",
                   help="stage1 kernels: the dispatch of TOKENSPEED_PETIT_PIPELINED_DISPATCH "
                   "(Kernels(pipelined_dispatch=True), where the tree has it)")
    c.add_argument("--compute-inter", type=int, default=None, metavar="N",
                   help="the stage1 and stage2 kernels: TOKENSPEED_PETIT_LOGICAL_INTER's stage 1 and 2 computing "
                   "only N intermediate columns (Kernels(compute_inter=N), where the tree has it)")
    c.add_argument("--finish-combine", action="store_true",
                   help="stage1_fused_combine: the fused combine's finish handoff of "
                   "TOKENSPEED_PETIT_FUSED_COMBINE=2 (Kernels(finish_combine=True), where the tree has it)")
    c.add_argument("--zero-filler", action="store_true",
                   help="combine and stage1_fused_combine: the combine's filler-row zeroing of "
                   "TOKENSPEED_PETIT_COMBINE_ZERO_FILLER (Kernels(zero_filler=True), where the tree has it)")
    c.add_argument("--share-w2", action="store_true",
                   help="stage1_fused and stage1_fused_combine at --stage1-tile m64w8: the fused stage two's "
                   "tickets sharing W2 across two blocks of TOKENSPEED_PETIT_STAGE2_SHARE_W2 "
                   "(Kernels(share_w2=True), where the tree has it)")
    c.add_argument("--lists-ahead", action="store_true",
                   help="the stage1 kernels with --pipelined-dispatch: the producers pushing their lists back to back "
                   "of TOKENSPEED_PETIT_PUSH_LISTS_AHEAD (Kernels(lists_ahead=True), where the tree has it)")
    c.add_argument("--combine-reducers", type=int, default=None, metavar="R",
                   help="stage1_fused_combine with --finish-combine: only CTAs 0..R-1 wait and reduce, the others "
                   "leave after their stage-two tickets, of TOKENSPEED_PETIT_COMBINE_REDUCERS "
                   "(Kernels(combine_reducers=R), where the tree has it)")
    c.add_argument("--weight-policy", action="store_true",
                   help="stage1_fused and stage1_fused_combine: each ticket's weight loads cached for an expert with "
                   "several blocks and non-temporal for a lone one, of TOKENSPEED_PETIT_WEIGHT_POLICY "
                   "(Kernels(weight_policy=True), where the tree has it)")
    c.add_argument("--stage2-quad", action="store_true",
                   help="with --share-w2: an expert's full 128-row quads taking four-block stage-two tickets, of "
                   "TOKENSPEED_PETIT_STAGE2_QUAD (Kernels(share_w2_quad=True)), only on a tree that has it: a tree "
                   "whose Kernels lacks the keyword is refused with the reason")
    c.add_argument("--share-w13", action="store_true",
                   help="stage1_fused and stage1_fused_combine at --stage1-tile m64w8: an expert's full 128-row pairs "
                   "of stage-1 tiles taking tall tickets of TOKENSPEED_PETIT_STAGE1_SHARE_W13 (Kernels(share_w13=True)), "
                   "only on a tree that has it: a tree whose Kernels lacks the keyword is refused with the reason")
    c.add_argument("--routing", choices=("bias", "hash"), default=None,
                   help="sqrt_softplus_topk, gluon_sqrt_softplus_topk: the correction bias (default) or hash routing")
    c.add_argument("--splits", type=int, default=None, metavar="S",
                   help="gluon_sqrt_softplus_topk: FP32 split-K logit partials (the gfx950 router GEMV's: 8), "
                        "default 1; sqrt_softplus_topk: the same, where the tree's Triton top-k takes them")
    c.add_argument("--route-remap", type=int, default=None, metavar="R", choices=(1, 8),
                   help="sqrt_softplus_topk, gluon_sqrt_softplus_topk: the launch with route_remap of "
                   "TOKENSPEED_DSV41_ROUTER_FUSED_REMAP over an R-column table (1: a static placement's map, 8: "
                   "replica tables), where the tree has it")
    c.add_argument("--ep", type=int, default=None, choices=(4, 8), help="Petit kernels: EP size (default 4)")
    c.add_argument("--capacity", type=int, default=None,
                   help="Petit kernels: per-rank token capacity the workspace is sized for (default 1024)")
    c.add_argument("--mnk", default=None, type=lambda s: tuple(int(x) for x in s.split(",")),
                   help="mxfp8_decode, mxfp8_large, mxfp8_grouped: M,N,K (mxfp8_grouped: N and K a group)")
    c.add_argument("--config", default=None, type=lambda s: tuple(int(x) for x in s.split(",")),
                   help="mxfp8_decode: 8 ints instead of _choose_config's; mxfp8_large: BLOCK_M,BLOCK_N,SPLITS "
                        "instead of _native_launch_config's at any row (dep8_regions.uses_tables forced for the "
                        "launch; exit 2 if the launcher still compiles another tile); mxfp8_grouped: 8 ints "
                        "instead of grouped_decode_config's decode tile; router_splitk_gemm: "
                        "BLOCK_M,BLOCK_N,BLOCK_K,K_ITERS[,WAVES[,XCD_SLABS]] instead of router_splitk_config's")
    c.add_argument("--fp32-scales", action="store_true",
                   help="mxfp8_large: the FP32 block-scale contract, _fp32_launch_config's tile (no --config)")
    c.add_argument("--groups", type=int, default=None, help="mxfp8_grouped: groups (default 8)")
    c.add_argument("--quant-out", action="store_true",
                   help="mxfp8_grouped: the group-32 E4M3 output (the decode kernel's QUANT_OUT epilogue)")
    c.add_argument("--b-preshuffled", action="store_true",
                   help="mxfp8_decode, mxfp8_large, mxfp8_grouped: B as the (16, 16)-preshuffled weight "
                        "(b_preshuffled=True; refused on a tree whose launchers lack it); mxfp8_decode on main's "
                        "decode._launch: main's preshuffled weight (B_preshuffled, its own config)")
    c.add_argument("--shuffled-scales", action="store_true",
                   help="mxfp8_large: the weight scales also in main's #4563 shuffled order (shuffled_B_scales), "
                        "as main's served call passes them")
    c.add_argument("--rows", type=int, default=None,
                   help="dsv41_selected: query rows (default 768); dsv41_dense_prefill: query tokens (default 2560); "
                        "the mhc_* kernels: decode rows (default 450; mhc_seam at most 1024); router_splitk_gemm: "
                        "the gate's rows (default 470); petit_launch: the call's rows a rank (required)")
    c.add_argument("--force-decode-mode", action="append", default=None, metavar="MODE=ROWS",
                   help="petit_launch: force Gluon Petit's decode mode MODE on for calls of 1..ROWS rows a rank (0 "
                        "off) through the tree's kDecodeModesForced hook, set before the launch objects are built "
                        "(repeatable; DECODE_MODES_FORCED_RULE); a tree without the hook is refused (force "
                        "TOKENSPEED_PETIT_<MODE>=N there)")
    c.add_argument("--input-bf16", action="store_true",
                   help="petit_launch: the call hands Stage1 BF16 rows to quantize (MegaMoEParams.input_bf16, "
                        "TOKENSPEED_PETIT_FUSED_QUANT's calls)")
    c.add_argument("--consumer", choices=("attention", "ffn"), default=None,
                   help="the mhc_* kernels: the attention seam's layer input with group-32 codes (default) or the "
                        "FFN seam's BF16 one")
    c.add_argument("--heads", type=int, default=None,
                   help="dsv41_selected, dsv41_dense_prefill: query heads (default 64)")
    c.add_argument("--width", type=int, default=None,
                   help="dsv41_dense_prefill: selected rows a token (default 640); dsv41_index_select: logits "
                        "columns (default 12288)")
    c.add_argument("--index-topk", type=int, default=None, help="dsv41_index_select: picks a row (default 512)")
    c.add_argument("--index-candidates", action="store_true",
                   help="dsv41_index_select: a consumer layer's call (candidate blocks map columns to rows)")
    c.add_argument("--index-no-limits", action="store_true",
                   help="dsv41_index_select: no live widths (default: a full layer's call with them)")
    c.add_argument("--index-path", choices=INDEX_SELECT_PATHS, default=None,
                   help="dsv41_index_select: the tree's route (auto, default), the radix select or the two-pass "
                        "select (where the tree has the radix select)")
    c.add_argument("--kv-rows", type=int, default=None, help="dsv41_dense_prefill: workspace rows (default 4096)")
    c.add_argument("--kv-fp8", action="store_true",
                   help="dsv41_dense_prefill: an E4M3 workspace (the opt-in FP8-dot kernel)")
    c.add_argument("--no-rope", action="store_true", help="dsv41_selected: no RoPE epilogue")
    c.add_argument("--swa-only", action="store_true", help="dsv41_selected: no global reader")
    c.add_argument("--waves", action="store_true", help="dsv41_selected: the opt-in eight-wave kernel")
    c.add_argument("--fp8", action="store_true", help="dsv41_selected (with --waves): the FP8 operand mode")
    c.add_argument("--query-rope", action="store_true",
                   help="dsv41_selected: the query's RoPE in the kernel (the launcher's query_cos_sin)")
    c.add_argument("--kv-e4m3", action="store_true",
                   help="dsv41_selected: 512-byte E4M3 cache rows at unit scale (TOKENSPEED_DSV41_KV_E4M3=1's format)")
    c.add_argument("--qo-rope", action="store_true",
                   help="dsv41_dense_prefill (with --kv-fp8): the FP8 kernel's fused query and output RoPE")
    c.add_argument("--out-group32", action="store_true",
                   help="dsv41_selected (with --waves and --fp8 or --kv-e4m3), dsv41_dense_prefill (with --kv-fp8): "
                        "the group-32 E4M3 / UE8M0 output epilogue (the launch's out_group32, or out and out_scales "
                        "where the launcher takes main's out_scales: the FP8 wo_a's input)")
    c.add_argument("--persistent", action="store_true",
                   help="dsv41_selected with --waves: the eight-wave kernel's persistent work-list mode")
    r = sub.add_parser("route")
    r.add_argument("--ts-src", required=True, type=Path)
    r.add_argument("--shape", action="append", required=True, metavar="NAME=N,K",
                   help="a GEMM's weight shape (repeatable)")
    r.add_argument("--rows", default="1-1024", metavar="LO-HI", help="the rows M, inclusive (default 1-1024)")
    r.add_argument("--json", action="store_true", help="one JSON list of the runs instead of text lines")
    r.add_argument("--b-preshuffled", action="store_true",
                   help="each weight the tree's load would preshuffle (as TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1 loads "
                        "every projection) carries the preshuffled mark: the preshuffled weight's decode buckets and "
                        "the 128x256psh tile where the tree has them; a marked shape's lines end ' preshuffled'")
    r.add_argument("--configs", action="store_true",
                   help="also each decode-kernel row's decode config (tile=dec<8 ints>, splits its SPLIT_K) and, on a "
                        "tree without _native_launch_config, a large-tile row's MXFP8_BLOCK_M x MXFP8_BLOCK_N tile and "
                        "_mxfp8_num_splits")
    r.add_argument("--outside", metavar="MODULE:TABLE",
                   help="route only the rows TREE's region table MODULE:TABLE leaves to main (OUTSIDE_RULE)")
    r.add_argument("--spans", action="store_true",
                   help="with --outside: print each shape's spans (NAME N K FIRST LAST) instead of routing them")
    d = sub.add_parser("compare")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--diff", action="store_true",
                   help="also print the differing instruction lines ('-' a's, '+' b's; diff_lines), one a line")
    dd = sub.add_parser("compare-dirs")
    dd.add_argument("old", type=Path)
    dd.add_argument("new", type=Path)
    pm = sub.add_parser("petit-matrix")
    pm.add_argument("--out", required=True, type=Path, help="the matrix directory (listings, info lines, caches)")
    pm.add_argument("--side", action="append", nargs="+", required=True, metavar="ARG",
                    help="LABEL TREE [VAR=VALUE ...]: a labelled tree and its switch set (repeatable)")
    pm.add_argument("--pair", action="append", required=True, metavar="A:B[@LO-HI]",
                    help="compare side B against side A, on the cases of LO <= ROWS <= HI only when given")
    pm.add_argument("--case", action="append", default=[], metavar="PROFILE,EP,ROWS")
    pm.add_argument("--cases", type=Path, metavar="FILE", help="cases, one 'PROFILE EP ROWS' a line")
    pm.add_argument("--capacity", type=int, default=32768, help="per-rank capacity (default 32768)")
    pm.add_argument("--jobs", type=int, default=1, help="compiles at once (default 1)")
    pm.add_argument("--reuse", action="store_true", help="compile only the cases whose .info DIR lacks")
    pm.add_argument("--drop-caches", action="store_true", help="remove each compile's Triton cache after it")
    f = sub.add_parser("facts")
    f.add_argument("listing")
    f.add_argument("--region", action="append", default=[], metavar="NAME=FILE_REGEX",
                   help="instructions after a .loc in a matching source file, until a .loc in another file")
    f.add_argument("--inherit", default=r"standard\.py|core\.py|_triton",
                   help="source files whose .loc keeps the current region")
    f.add_argument("--loops", action="store_true", help="also each innermost loop's mix (LOOP_RULE)")
    f.add_argument("--phases", action="store_true",
                   help="also the prologue's, the one innermost loop's and the epilogue's mix (PHASE_RULE)")
    f.add_argument("--json", action="store_true", help="one JSON object instead of text lines")
    fm = sub.add_parser("flydsl-meta")
    fm.add_argument("artifacts", nargs="+", type=Path)
    fm.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "flydsl-meta":
        rows = [{"artifact": str(p), **k} for p in a.artifacts for k in flydsl_meta(p)]
        if a.json:
            import json
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                print(" ".join(f"{k}={v}" for k, v in r.items()))
        return 0 if rows else 1
    if a.cmd == "facts":
        regions = []
        for spec in a.region:
            name, sep, rx = spec.partition("=")
            if not sep or not name or not rx:
                ap.error(f"--region takes NAME=FILE_REGEX, not {spec!r}")
            regions.append((name, rx))
        text = Path(a.listing).read_text()
        r = facts(text, regions, a.inherit)
        if a.loops:
            r["loops"] = loops(text)
        if a.phases:
            try:
                r["phases"] = phases(text)
            except ValueError as error:
                ap.error(str(error))
        if a.json:
            import json
            print(json.dumps(r))
        else:
            print("resources " + " ".join(f"{k}={v}" for k, v in r["resources"].items()))
            for name, mix in [("kernel", r["kernel"]), *r["regions"].items()]:
                print(f"{name} " + " ".join(f"{k}={v}" for k, v in mix.items()))
            for loop in r.get("loops", []):
                print("loop " + " ".join(f"{k}={v}" for k, v in loop.items()))
            for name, mix in r.get("phases", {}).items():
                print(f"phase {name} " + " ".join(f"{k}={v}" for k, v in mix.items()))
        return 0
    if a.cmd == "route":
        shapes = []
        for spec in a.shape:
            name, sep, nk = spec.partition("=")
            dims = nk.split(",")
            if not sep or not name or len(dims) != 2 or not all(x.isdigit() and int(x) > 0 for x in dims):
                ap.error(f"--shape takes NAME=N,K with positive N and K, not {spec!r}")
            if int(dims[1]) % 32:
                ap.error(f"--shape {spec}: K must be a multiple of 32 (the UE8M0 scale group)")
            shapes.append((name, int(dims[0]), int(dims[1])))
        lo, sep, hi = a.rows.partition("-")
        if not sep or not lo.isdigit() or not hi.isdigit() or not 1 <= int(lo) <= int(hi):
            ap.error(f"--rows takes LO-HI with 1 <= LO <= HI, not {a.rows!r}")
        if a.outside is not None:
            module, sep, attr = a.outside.partition(":")
            if not sep or not module or not attr:
                ap.error(f"--outside takes MODULE:TABLE, not {a.outside!r}")
        elif a.spans:
            ap.error("--spans applies with --outside only")
        os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
        if a.outside is None:
            runs = mm_route(a.ts_src.resolve(), shapes, range(int(lo), int(hi) + 1),
                            b_preshuffled=a.b_preshuffled, configs=a.configs)
        else:
            spans = region_outside_spans(a.ts_src.resolve(), a.outside, shapes, int(lo), int(hi))
            if a.spans:
                for span in spans:
                    print(*span)
                return 0
            runs = []
            for name, n, k, first, last in spans:
                runs += mm_route(a.ts_src.resolve(), [(name, n, k)], range(first, last + 1),
                                 b_preshuffled=a.b_preshuffled, configs=a.configs)
        if a.json:
            import json
            print(json.dumps(runs))
        else:
            for r_ in runs:
                sp = "-" if r_["splits"] is None else "-".join(map(str, sorted(set(r_["splits"]))))
                print(f"{r_['name']} {r_['n']},{r_['k']} rows {r_['first']}-{r_['last']} kernel={r_['kernel']} "
                      f"tile={r_['tile']} splits={sp}" + (" preshuffled" if r_.get("b_preshuffled") else "")
                      + "".join(f" {f}" for f in r_.get("launch_flags", ())))
        return 0
    if a.cmd == "petit-matrix":
        sides = {}
        for side in a.side:
            if len(side) < 2 or not re.fullmatch(r"[A-Za-z0-9_.+-]+", side[0]) or side[0] in sides:
                ap.error(f"petit-matrix: --side {' '.join(side)}: expected a new LABEL ([A-Za-z0-9_.+-]) and TREE")
            if not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", sw) for sw in side[2:]):
                ap.error(f"petit-matrix: --side {side[0]}: switches are VAR=VALUE, not {' '.join(side[2:])}")
            sides[side[0]] = (side[1], side[2:])
        pairs = []
        for spec in a.pair:
            m = re.fullmatch(r"([^:@]+):([^:@]+)(?:@(\d+)-(\d+))?", spec)
            if not m or m.group(1) not in sides or m.group(2) not in sides:
                ap.error(f"petit-matrix: --pair {spec}: expected A:B[@LO-HI] of two --side labels")
            pairs.append((m.group(1), m.group(2), int(m.group(3) or 1), int(m.group(4) or sys.maxsize)))
        specs = [tuple(c.split(",")) for c in a.case]
        if a.cases:
            specs += [tuple(line.split()) for line in a.cases.read_text().splitlines() if line.strip()]
        cases = []
        for spec in specs:
            if (len(spec) != 3 or spec[0] not in PROFILES or spec[1] not in ("4", "8") or not spec[2].isdigit()
                    or int(spec[2]) < 1):
                ap.error(f"petit-matrix: case {' '.join(spec)}: expected PROFILE ({', '.join(PROFILES)}), EP (4 or 8) "
                         f"and ROWS > 0")
            cases.append((spec[0], int(spec[1]), int(spec[2])))
        if not cases:
            ap.error("petit-matrix: give --case or --cases")
        if a.jobs < 1 or a.capacity < 1:
            ap.error("petit-matrix: --jobs and --capacity must be positive")
        if not a.reuse and a.out.exists() and any(a.out.iterdir()):
            ap.error(f"petit-matrix: {a.out} is not empty (--reuse reads an earlier run's)")
        lines, failures = petit_matrix(a.out, sides, pairs, cases, a.capacity, a.jobs, a.reuse, a.drop_caches)
        for failure in failures:
            print(f"compile_check.py petit-matrix: {failure}", file=sys.stderr)
        for line in lines:
            print(line)
        return 1 if failures else 0
    if a.cmd == "compare-dirs":
        for root in (a.old, a.new):
            if not root.is_dir():
                ap.error(f"compare-dirs: {root} is not a directory")
        r = compare_dirs(a.old, a.new)
        for kind, label in (("differ", "differ"), ("assert_site", "same-but-assert-site"), ("only_old", "only-old"),
                            ("only_new", "only-new")):
            for name in r[kind]:
                print(f"{label} {name}")
        sites = f"same-but-assert-site {len(r['assert_site'])}, " if r["assert_site"] else ""
        print(f"compared {r['compared']}, identical {r['compared'] - len(r['differ']) - len(r['assert_site'])}, "
              f"{sites}differ {len(r['differ'])}, only-old {len(r['only_old'])}, only-new {len(r['only_new'])}")
        return 0 if not (r["differ"] or r["assert_site"] or r["only_old"] or r["only_new"]) else 1
    if a.cmd == "compare":
        r = compare(Path(a.a).read_text(), Path(a.b).read_text())
        sites = (f" verdict=same-but-assert-site assert_site_lines={r['assert_site_lines']}"
                 if r["verdict"] == "same-but-assert-site" else "")
        print(f"identical={r['identical']}{sites} lines={r['lines']} sha256={r['sha256']}")
        if a.diff:
            for line in diff_lines(Path(a.a).read_text(), Path(a.b).read_text()):
                print(line)
        return 0 if r["identical"] else 1
    if a.kernel in CONFIG_INTS and (a.mnk is None or len(a.mnk) != 3):
        ap.error(f"--kernel {a.kernel} needs --mnk M,N,K")
    if a.kernel not in CONFIG_INTS and (a.mnk is not None or (a.config is not None
                                                             and a.kernel != "router_splitk_gemm")):
        ap.error(f"--mnk and --config apply to --kernel {', '.join(CONFIG_INTS)} only (--config also to "
                 f"router_splitk_gemm), not {a.kernel}")
    if a.kernel != "mxfp8_grouped" and (a.groups is not None or a.quant_out):
        ap.error(f"--groups and --quant-out apply to --kernel mxfp8_grouped only, not {a.kernel}")
    if a.b_preshuffled and a.kernel not in CONFIG_INTS:
        ap.error(f"--b-preshuffled applies to --kernel {', '.join(CONFIG_INTS)} only, not {a.kernel}")
    if a.b_preshuffled and a.fp32_scales:
        ap.error("--b-preshuffled takes UE8M0 scales, not --fp32-scales")
    if a.shuffled_scales and (a.kernel != "mxfp8_large" or a.fp32_scales):
        ap.error("--shuffled-scales applies to --kernel mxfp8_large with UE8M0 scales only")
    if a.groups is not None and a.groups < 1:
        ap.error("--groups must be positive")
    if a.fp32_scales and (a.kernel != "mxfp8_large" or a.config is not None):
        ap.error("--fp32-scales applies to --kernel mxfp8_large without --config only")
    if a.kernel == "router_splitk_gemm":
        if a.config is not None and len(a.config) not in (4, 5, 6):
            ap.error("--config takes 4 to 6 ints (BLOCK_M,BLOCK_N,BLOCK_K,K_ITERS[,WAVES[,XCD_SLABS]]) for --kernel "
                     "router_splitk_gemm")
    elif a.config is not None and len(a.config) != CONFIG_INTS[a.kernel]:
        ap.error(f"--config takes {CONFIG_INTS[a.kernel]} ints for --kernel {a.kernel}")
    if (a.kernel not in ("dsv41_selected", "dsv41_dense_prefill", "dsv41_index_select", "dsv41_index_qpack",
                         "router_splitk_gemm", "petit_launch", *MHC_KERNELS) and a.rows is not None):
        ap.error(f"--rows applies to --kernel dsv41_selected, dsv41_dense_prefill, dsv41_index_select, "
                 f"dsv41_index_qpack and the mhc_* kernels only (and router_splitk_gemm and petit_launch), not "
                 f"{a.kernel}")
    if a.kernel == "petit_launch" and a.rows is None:
        ap.error("--kernel petit_launch needs --rows (the call's rows a rank)")
    if a.asm_dir is not None and a.kernel != "petit_launch":
        ap.error(f"--asm-dir applies to --kernel petit_launch only, not {a.kernel}")
    if a.input_bf16 and a.kernel != "petit_launch":
        ap.error(f"--input-bf16 applies to --kernel petit_launch only, not {a.kernel}")
    if a.force_decode_mode is not None and a.kernel != "petit_launch":
        ap.error(f"--force-decode-mode applies to --kernel petit_launch only, not {a.kernel}")
    try:
        forced = parse_forced_decode_modes(a.force_decode_mode)
    except ValueError as error:
        ap.error(str(error))
    index_only = (a.index_topk is not None or a.index_candidates or a.index_no_limits or a.index_path is not None)
    if a.kernel != "dsv41_index_select" and index_only:
        ap.error(f"--index-topk, --index-candidates, --index-no-limits and --index-path apply to --kernel "
                 f"dsv41_index_select only, not {a.kernel}")
    if a.index_topk is not None and not 1 <= a.index_topk <= 2048:
        ap.error("--index-topk must be in [1, 2048]")
    if a.kernel not in ("dsv41_selected", "dsv41_dense_prefill") and a.heads is not None:
        ap.error(f"--heads applies to --kernel dsv41_selected and dsv41_dense_prefill only, not {a.kernel}")
    if a.kernel not in MHC_KERNELS and a.consumer is not None:
        ap.error(f"--consumer applies to the mhc_* kernels only, not {a.kernel}")
    if a.kernel == "mhc_seam" and a.rows is not None and a.rows > 1024:
        ap.error("--rows of mhc_seam is at most 1024 (decode rows)")
    selected_only = ("no_rope", "swa_only") + SELECTED_SWITCHES
    if a.kernel != "dsv41_selected" and any(getattr(a, k) for k in selected_only):
        flags = ["--" + k.replace("_", "-") for k in selected_only]
        ap.error(f"{', '.join(flags[:-1])} and {flags[-1]} apply to --kernel dsv41_selected only, not {a.kernel}")
    if (a.persistent or a.fp8) and not a.waves:
        ap.error("--persistent and --fp8 are modes of the eight-wave kernel: give --waves too")
    if a.persistent and a.fp8:
        ap.error("--persistent has no FP8 mode")
    if a.query_rope and (not a.waves or a.persistent):
        ap.error("--query-rope compiles the eight-wave grid kernel's prologue: give --waves, not --persistent")
    if a.qo_rope and not (a.kernel == "dsv41_dense_prefill" and a.kv_fp8):
        ap.error("--qo-rope applies to --kernel dsv41_dense_prefill with --kv-fp8 only")
    if a.out_group32 and not ((a.kernel == "dsv41_selected" and a.waves and (a.fp8 or a.kv_e4m3)
                               and not a.persistent)
                              or (a.kernel == "dsv41_dense_prefill" and a.kv_fp8)):
        ap.error("--out-group32 applies to --kernel dsv41_selected with --waves and --fp8 or --kv-e4m3, or "
                 "dsv41_dense_prefill with --kv-fp8 only")
    if a.kernel not in ("dsv41_dense_prefill", "dsv41_index_select") and a.width is not None:
        ap.error(f"--width applies to --kernel dsv41_dense_prefill and dsv41_index_select only, not {a.kernel}")
    if a.kernel != "dsv41_dense_prefill" and (a.kv_rows is not None or a.kv_fp8):
        ap.error(f"--kv-rows and --kv-fp8 apply to --kernel dsv41_dense_prefill only, not {a.kernel}")
    if a.kernel not in TOPK_KERNELS and (a.routing or a.splits is not None or a.route_remap):
        ap.error(f"--routing, --splits and --route-remap apply to --kernel {' and '.join(TOPK_KERNELS)} only, "
                 f"not {a.kernel}")
    if a.splits is not None and a.splits < 1:
        ap.error("--splits applies to the top-k kernels and must be positive")
    if (a.rows is not None and a.rows < 1) or (a.heads is not None and a.heads < 1):
        ap.error("--rows and --heads must be positive")
    if (a.width is not None and a.width < 1) or (a.kv_rows is not None and a.kv_rows < 1):
        ap.error("--width and --kv-rows must be positive")
    if a.kernel not in (*PETIT_KERNELS, "petit_launch") and (a.ep is not None or a.capacity is not None):
        ap.error(f"--ep and --capacity apply to the Petit kernels ({', '.join(PETIT_KERNELS)}) only, not {a.kernel}")
    if not a.kernel.startswith("stage1") and a.stage1_tile is not None:
        ap.error(f"--stage1-tile applies to --kernel stage1, stage1_n128, stage1_bf16, stage1_fused or "
                 f"stage1_fused_combine only, not {a.kernel}")
    if a.capacity is not None and a.capacity < 1:
        ap.error("--capacity must be positive")
    if a.pipelined_dispatch and not a.kernel.startswith("stage1"):
        ap.error(f"--pipelined-dispatch applies to the stage1 kernels only, not {a.kernel}")
    if a.compute_inter is not None and not a.kernel.startswith(("stage1", "stage2")):
        ap.error(f"--compute-inter applies to the stage1 and stage2 kernels only, not {a.kernel}")
    if a.compute_inter is not None and (a.compute_inter < 512 or a.compute_inter % 256):
        ap.error("--compute-inter must be a multiple of 256, at least 512")
    if a.finish_combine and a.kernel != "stage1_fused_combine":
        ap.error(f"--finish-combine applies to stage1_fused_combine only, not {a.kernel}")
    if a.zero_filler and a.kernel not in ("combine", "stage1_fused_combine"):
        ap.error(f"--zero-filler applies to combine and stage1_fused_combine only, not {a.kernel}")
    if a.share_w2 and (a.kernel not in ("stage1_fused", "stage1_fused_combine") or a.stage1_tile != "m64w8"):
        ap.error(f"--share-w2 applies to stage1_fused and stage1_fused_combine at --stage1-tile m64w8 only, not "
                 f"{a.kernel} at {a.stage1_tile or 'm32'}")
    if a.weight_policy and a.kernel not in ("stage1_fused", "stage1_fused_combine"):
        ap.error(f"--weight-policy applies to stage1_fused and stage1_fused_combine only, not {a.kernel}")
    if a.share_w13 and (a.kernel not in ("stage1_fused", "stage1_fused_combine") or a.stage1_tile != "m64w8"):
        ap.error(f"--share-w13 applies to stage1_fused and stage1_fused_combine at --stage1-tile m64w8 only, not "
                 f"{a.kernel} at {a.stage1_tile or 'm32'}")
    if a.stage2_quad and not a.share_w2:
        ap.error("--stage2-quad applies with --share-w2 only")
    if a.lists_ahead and (not a.kernel.startswith("stage1") or not a.pipelined_dispatch):
        ap.error(f"--lists-ahead applies to the stage1 kernels with --pipelined-dispatch only, not {a.kernel}"
                 f"{'' if a.pipelined_dispatch else ' without --pipelined-dispatch'}")
    if a.combine_reducers is not None and (a.kernel != "stage1_fused_combine" or not a.finish_combine):
        ap.error(f"--combine-reducers applies to stage1_fused_combine with --finish-combine only, not {a.kernel}"
                 f"{'' if a.finish_combine else ' without --finish-combine'}")
    if a.combine_reducers is not None and (a.combine_reducers < 8 or a.combine_reducers % 8):
        ap.error("--combine-reducers must be a positive multiple of 8")
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    selected = ({"rows": a.rows or 768, "heads": a.heads or 64, "rope": not a.no_rope, "has_global": not a.swa_only,
                 **{k: getattr(a, k) for k in SELECTED_SWITCHES},
                 **({"out_group32": True} if a.out_group32 else {})} if a.kernel == "dsv41_selected" else None)
    dense_prefill = ({"rows": a.rows or 2560, "heads": a.heads or 64, "width": a.width or 640,
                      "kv_rows": a.kv_rows or 4096, "kv_fp8": a.kv_fp8, "qo_rope": a.qo_rope,
                      **({"out_group32": True} if a.out_group32 else {})}
                     if a.kernel == "dsv41_dense_prefill" else None)
    topk = ({"routing": a.routing or "bias", "splits": a.splits or 1, "route_remap": a.route_remap or 0}
            if a.kernel in TOPK_KERNELS else None)
    grouped = {"groups": a.groups or 8, "quant_out": a.quant_out} if a.kernel == "mxfp8_grouped" else None
    mhc = {"rows": a.rows or 450, "consumer": a.consumer or "attention"} if a.kernel in MHC_KERNELS else None
    router = ({"rows": a.rows or 470, "config": a.config} if a.kernel == "router_splitk_gemm" else None)
    index_select = ({"rows": a.rows or 8192, "width": a.width or 12288, "topk": a.index_topk or 512,
                     "candidates": a.index_candidates, "limits": not a.index_no_limits,
                     "path": a.index_path or "auto"} if a.kernel == "dsv41_index_select"
                    else {"rows": a.rows or 8192} if a.kernel == "dsv41_index_qpack" else None)
    asm, info = compile_kernel(a.ts_src.resolve(), a.kernel, a.profile, a.mnk, a.config, selected,
                               a.stage1_tile or "m32", a.ep or 4, a.capacity or 1024, dense_prefill,
                               # passed only when given: a call without them keeps compile_kernel's earlier signature
                               **({"topk": topk} if topk is not None else {}),
                               **({"fp32_scales": True} if a.fp32_scales else {}),
                               **({"grouped": grouped} if grouped is not None else {}),
                               **({"mhc": mhc} if mhc is not None else {}),
                               **({"router": router} if router is not None else {}),
                               **({"index_select": index_select} if index_select is not None else {}),
                               **({"petit_launch": {"rows": a.rows, "input_bf16": a.input_bf16,
                                                    **({"forced_decode_modes": forced} if forced else {})}}
                                  if a.kernel == "petit_launch" else {}),
                               **({"b_preshuffled": True} if a.b_preshuffled else {}),
                               **({"shuffled_scales": True} if a.shuffled_scales else {}),
                               **{name: getattr(a, dest) for name, dest, _ in PETIT_SWITCHES if getattr(a, dest)})
    listings = info.pop("listings", None)
    if a.asm_out:
        Path(a.asm_out).write_text(asm)
    if a.asm_dir is not None:
        a.asm_dir.mkdir(parents=True, exist_ok=True)
        for name, text in (listings or {}).items():
            (a.asm_dir / name).write_text(text)
    print(" ".join(f"{k}={v}" for k, v in info.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
