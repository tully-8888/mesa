/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"

/*
 * Overlap consecutive guarded texture samples in AGX3 fragment shaders by:
 *
 * 1. Pulling exact `f2f16*` conversions of guarded 32-bit texture results out
 *    of `if` arms across merge phis whose fallback arm is a lossless FP16
 *    constant (+0.0, -0.0, or normal finite value), undef, or matching
 *    conversion. When float-controls preserve FP16 denorms and prevent
 *    narrowing texture returns to FP16, the trailing `f2f16` inside the `then`
 *    arm otherwise forces a full texture latency stall before the arm can exit.
 *
 * 2. Sinking pure-ALU consumers of texture results across consecutive
 *    side-effect-free guarded texture `if`s inside the same CF list, bounded
 *    by both a per-window sample-count / result-size budget and per-block live
 *    register pressure so we overlap independent texture fetches across AGX3
 *    scoreboard slots without raising peak register pressure or inducing
 *    spills.
 */

#define AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS  12u
#define AGX_NIR_FRAG_SAMPLE_SINK_HALVES   48u
#define AGX_NIR_FRAG_SAMPLE_MIN_CEILING   80u
#define AGX_NIR_FRAG_SAMPLE_MAX_CEILING   120u
#define AGX_NIR_FRAG_SAMPLE_RA_HEADROOM   16u

#define FRAG_SAMPLE_DEPENDENT 1u

static inline unsigned
def_halves(const nir_def *def)
{
   return def->num_components * DIV_ROUND_UP(def->bit_size, 16);
}

static bool
def_uses_gpr(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return false;
   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_preamble)
      return false;
   return true;
}

static bool
instr_blocks_tex_sink(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
   case nir_instr_type_tex:
      return false;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const unsigned flags = nir_intrinsic_infos[intr->intrinsic].flags;
      if (!(flags & NIR_INTRINSIC_CAN_ELIMINATE))
         return true;
      switch (intr->intrinsic) {
      case nir_intrinsic_barrier:
      case nir_intrinsic_intersect_ray_agx:
      case nir_intrinsic_continue_ray_agx:
      case nir_intrinsic_enter_query_agx:
      case nir_intrinsic_intersect_ray_gen1_agx:
      case nir_intrinsic_continue_ray_gen1_agx:
      case nir_intrinsic_rt_scs_barrier_agx:
      case nir_intrinsic_sample_mask_agx:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
         return true;
      default:
         return false;
      }
   }
   default:
      return true;
   }
}

static bool
block_blocks_tex_sink(const nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr_blocks_tex_sink(instr))
         return true;
   }
   return false;
}

/* A flat single-level `if` containing at least one texture instruction and no
 * side effects, barriers, discards, or control-flow exits. */
static bool
is_crossable_tex_if(nir_if *nif, bool check_reachable)
{
   if (!exec_list_is_singular(&nif->then_list) ||
       !exec_list_is_singular(&nif->else_list))
      return false;

   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   if (check_reachable &&
       (nir_block_is_unreachable(then_blk) ||
        nir_block_is_unreachable(else_blk)))
      return false;

   bool has_tex = false;
   nir_foreach_instr(instr, then_blk) {
      if (instr_blocks_tex_sink(instr))
         return false;
      if (instr->type == nir_instr_type_tex)
         has_tex = true;
   }
   nir_foreach_instr(instr, else_blk) {
      if (instr_blocks_tex_sink(instr))
         return false;
      if (instr->type == nir_instr_type_tex)
         has_tex = true;
   }

   return has_tex;
}

static bool
is_f2f16_op(nir_op op)
{
   return op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz;
}

/* True iff converting FP16 `h` -> FP32 -> FP16 produces the exact bit pattern
 * `h` under every IEEE-754 rounding mode and denorm mode (preserve or FTZ). */
static bool
is_exact_roundtrip_f16(uint16_t h)
{
   const unsigned exp = (h >> 10) & 0x1fu;
   const unsigned mant = h & 0x3ffu;
   if (exp == 0x1fu)
      return false; /* NaN / Inf */
   if (exp == 0 && mant != 0)
      return false; /* Subnormal: could flush under FTZ */
   return true;     /* +0.0, -0.0, or normal finite FP16 */
}

struct f2f16_phi_cand {
   nir_alu_instr *conv;
   nir_alu_instr *other_conv;
   nir_phi_instr *phi;
   nir_def *tex_src;
   uint8_t tex_swiz;
   bool other_is_const;
   bool other_is_undef;
   uint16_t const_h;
};

static bool
match_f2f16_phi_use(nir_alu_instr *conv, nir_block *arm_blk,
                    nir_block *other_blk, nir_block *merge,
                    struct f2f16_phi_cand *out)
{
   if (!is_f2f16_op(conv->op) || conv->def.bit_size != 16 ||
       conv->def.num_components != 1 || conv->src[0].src.ssa->bit_size != 32)
      return false;

   if (!list_is_singular(&conv->def.uses) || nir_def_used_by_if(&conv->def))
      return false;

   nir_src *use = list_first_entry(&conv->def.uses, nir_src, use_link);
   nir_instr *use_instr = nir_src_use_instr(use);
   if (use_instr->type != nir_instr_type_phi || use_instr->block != merge)
      return false;

   nir_phi_instr *phi = nir_instr_as_phi(use_instr);
   if (phi->def.bit_size != 16 || phi->def.num_components != 1)
      return false;

   nir_def *arm_val = NULL;
   nir_def *other_val = NULL;
   unsigned nsrcs = 0;
   nir_foreach_phi_src(psrc, phi) {
      nsrcs++;
      if (psrc->pred == arm_blk)
         arm_val = psrc->src.ssa;
      else if (psrc->pred == other_blk)
         other_val = psrc->src.ssa;
   }
   if (nsrcs != 2 || arm_val != &conv->def || !other_val)
      return false;

   memset(out, 0, sizeof(*out));
   out->conv = conv;
   out->phi = phi;
   out->tex_src = conv->src[0].src.ssa;
   out->tex_swiz = conv->src[0].swizzle[0];

   nir_instr *other_instr = nir_def_instr(other_val);
   if (other_instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(other_instr);
      uint16_t h = lc->value[0].u16;
      if (!is_exact_roundtrip_f16(h))
         return false;
      out->other_is_const = true;
      out->const_h = h;
      return true;
   }

   if (other_instr->type == nir_instr_type_undef) {
      out->other_is_undef = true;
      return true;
   }

   if (other_instr->type == nir_instr_type_alu &&
       other_instr->block == other_blk) {
      nir_alu_instr *oconv = nir_instr_as_alu(other_instr);
      if (oconv->op == conv->op &&
          oconv->fp_math_ctrl == conv->fp_math_ctrl &&
          oconv->src[0].src.ssa->bit_size == 32 &&
          list_is_singular(&oconv->def.uses) &&
          !nir_def_used_by_if(&oconv->def)) {
         out->other_conv = oconv;
         return true;
      }
   }

   return false;
}

static bool
sink_tex_f2f16_in_if(nir_function_impl *impl, nir_if *nif,
                     const unsigned *block_live, unsigned ceiling)
{
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   if (!merge || nir_block_is_unreachable(merge))
      return false;

   bool progress = false;
   nir_block *arms[2] = {then_blk, else_blk};
   for (unsigned a = 0; a < 2; ++a) {
      nir_block *arm_blk = arms[a];
      nir_block *other_blk = arms[1 - a];
      if (block_live[arm_blk->index] >= ceiling)
         continue;

      nir_tex_instr *texs[16];
      unsigned nr_tex = 0;
      nir_foreach_instr(instr, arm_blk) {
         if (instr->type == nir_instr_type_tex && nr_tex < ARRAY_SIZE(texs))
            texs[nr_tex++] = nir_instr_as_tex(instr);
      }

      for (unsigned t = 0; t < nr_tex; ++t) {
         nir_tex_instr *tex = texs[t];
         if (tex->def.bit_size != 32 || nir_def_used_by_if(&tex->def))
            continue;

         /* Every use of `tex` inside `arm_blk` must be either a matching
          * `f2f16* -> phi(merge)` or a pure scalar channel `mov` feeding one.
          * If any other instruction in `arm_blk` consumes `tex`, `arm_blk`
          * already waits for `tex` internally. */
         struct f2f16_phi_cand cands[8];
         unsigned nr_cands = 0;
         bool ok = true;

         nir_foreach_use(use, &tex->def) {
            nir_instr *u = nir_src_use_instr(use);
            if (u->block != arm_blk) {
               if (u->type == nir_instr_type_phi && u->block == merge)
                  continue;
               ok = false;
               break;
            }
            if (u->type != nir_instr_type_alu) {
               ok = false;
               break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(u);
            if (alu->op == nir_op_mov && alu->def.num_components == 1) {
               /* Pure scalar extract feeding either merge phi or f2f16->phi. */
               if (nir_def_used_by_if(&alu->def)) {
                  ok = false;
                  break;
               }
               nir_foreach_use(mu, &alu->def) {
                  nir_instr *mui = nir_src_use_instr(mu);
                  if (mui->type == nir_instr_type_phi && mui->block == merge)
                     continue;
                  if (mui->type == nir_instr_type_alu &&
                      mui->block == arm_blk && nr_cands < ARRAY_SIZE(cands) &&
                      match_f2f16_phi_use(nir_instr_as_alu(mui), arm_blk,
                                          other_blk, merge,
                                          &cands[nr_cands])) {
                     cands[nr_cands].tex_src = &tex->def;
                     cands[nr_cands].tex_swiz = alu->src[0].swizzle[0];
                     nr_cands++;
                  } else {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  break;
            } else if (nr_cands < ARRAY_SIZE(cands) &&
                       match_f2f16_phi_use(alu, arm_blk, other_blk, merge,
                                           &cands[nr_cands])) {
               nr_cands++;
            } else {
               ok = false;
               break;
            }
         }

         if (!ok || nr_cands == 0)
            continue;

         /* Widening each converted channel from 16-bit to 32-bit adds +1 half
          * across the merge point until `f2f16` runs. */
         if (block_live[arm_blk->index] + nr_cands > ceiling)
            continue;

         for (unsigned c = 0; c < nr_cands; ++c) {
            struct f2f16_phi_cand *cd = &cands[c];
            nir_builder b = nir_builder_create(impl);

            /* Produce scalar 32-bit value in arm_blk (coalesced by RA). */
            b.cursor = nir_before_instr(&cd->conv->instr);
            nir_def *arm_f32 = cd->tex_src->num_components == 1
                                  ? cd->tex_src
                                  : nir_channel(&b, cd->tex_src, cd->tex_swiz);

            /* Produce matching 32-bit value for other_blk. */
            nir_def *other_f32 = NULL;
            if (cd->other_is_const) {
               b.cursor = nir_before_cf_node(&nif->cf_node);
               other_f32 = nir_imm_float(&b, _mesa_half_to_float(cd->const_h));
            } else if (cd->other_is_undef) {
               b.cursor = nir_before_cf_node(&nif->cf_node);
               other_f32 = nir_undef(&b, 1, 32);
            } else {
               b.cursor = nir_before_instr(&cd->other_conv->instr);
               nir_def *osrc = cd->other_conv->src[0].src.ssa;
               other_f32 =
                  osrc->num_components == 1
                     ? osrc
                     : nir_channel(&b, osrc, cd->other_conv->src[0].swizzle[0]);
            }

            nir_phi_instr *phi32 = nir_phi_instr_create(impl->function->shader);
            nir_def_init(&phi32->instr, &phi32->def, 1, 32);
            nir_phi_instr_add_src(phi32, arm_blk, arm_f32);
            nir_phi_instr_add_src(phi32, other_blk, other_f32);
            nir_instr_insert(nir_before_instr(&cd->phi->instr), &phi32->instr);

            b.cursor = nir_after_phis(merge);
            nir_alu_instr *new_conv =
               nir_alu_instr_create(impl->function->shader, cd->conv->op);
            new_conv->fp_math_ctrl = cd->conv->fp_math_ctrl;
            new_conv->src[0].src = nir_src_for_ssa(&phi32->def);
            nir_def_init(&new_conv->instr, &new_conv->def, 1, 16);
            nir_builder_instr_insert(&b, &new_conv->instr);

            nir_def_rewrite_uses(&cd->phi->def, &new_conv->def);
            nir_instr_remove(&cd->phi->instr);
            nir_instr_remove(&cd->conv->instr);
            if (cd->other_conv)
               nir_instr_remove(&cd->other_conv->instr);
            progress = true;
         }
      }
   }

   return progress;
}

static bool
src_is_independent(nir_src *src, void *data)
{
   return (nir_def_instr(src->ssa)->pass_flags & FRAG_SAMPLE_DEPENDENT) == 0;
}

/* Compute per-block live GPR half-register counts and SSA def table. */
static unsigned
compute_block_live_halves(nir_function_impl *impl, const nir_def **defs,
                          unsigned *block_live)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   unsigned peak = 0;
   nir_foreach_block(block, impl) {
      unsigned in_h = 0, out_h = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, idx) {
         if (idx < impl->ssa_alloc && defs[idx] && def_uses_gpr(defs[idx]))
            in_h += def_halves(defs[idx]);
      }
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, idx) {
         if (idx < impl->ssa_alloc && defs[idx] && def_uses_gpr(defs[idx]))
            out_h += def_halves(defs[idx]);
      }
      unsigned h = MAX2(in_h, out_h);
      block_live[block->index] = h;
      if (h > peak)
         peak = h;
   }
   return peak;
}

static unsigned
compute_def_live_end_in_window(const nir_def *def, nir_block *win_end)
{
   if (u_sparse_bitset_test(&win_end->live_out, def->index))
      return win_end->index;

   unsigned max_idx = nir_def_instr(def)->block->index;
   nir_foreach_use_including_if(use, def) {
      nir_block *ub = nir_src_get_block(use);
      if (ub->index > max_idx)
         max_idx = ub->index;
   }
   return MIN2(max_idx, win_end->index);
}

/* Sink pure-ALU texture consumers across a contiguous window of guarded
 * texture `if`s: top_blocks[0], ifs[0], top_blocks[1], ..., ifs[nr_ifs-1],
 * top_blocks[nr_ifs]. */
static bool
sink_tex_window(nir_function_impl *impl, nir_block **top_blocks,
                nir_if **ifs, unsigned nr_ifs, unsigned *block_live,
                unsigned *def_live_end, unsigned *def_live_gen,
                unsigned *live_gen, unsigned ceiling)
{
   assert(nr_ifs >= 2);
   nir_block *win_start = top_blocks[0];
   nir_block *win_end = top_blocks[nr_ifs];

   /* Reset pass_flags inside the window. */
   for (unsigned i = 0; i <= nr_ifs; ++i) {
      nir_foreach_instr(instr, top_blocks[i])
         instr->pass_flags = 0;
      if (i < nr_ifs) {
         nir_foreach_instr(instr, nir_if_first_then_block(ifs[i]))
            instr->pass_flags = 0;
         nir_foreach_instr(instr, nir_if_first_else_block(ifs[i]))
            instr->pass_flags = 0;
      }
   }

   /* Mark textures inside ifs[0..nr_ifs-2] (and top_blocks[1..nr_ifs-1], plus
    * top_blocks[0] when side-effect-free) within the per-window budget. */
   unsigned budget = AGX_NIR_FRAG_SAMPLE_SINK_HALVES;
   bool any_marked = false;
   for (unsigned i = 0; i < nr_ifs; ++i) {
      nir_block *scan[3] = {
         (i > 0 || !block_blocks_tex_sink(top_blocks[0])) ? top_blocks[i] : NULL,
         i + 1 < nr_ifs ? nir_if_first_then_block(ifs[i]) : NULL,
         i + 1 < nr_ifs ? nir_if_first_else_block(ifs[i]) : NULL,
      };
      for (unsigned s = 0; s < 3; ++s) {
         if (!scan[s])
            continue;
         nir_foreach_instr(instr, scan[s]) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const unsigned halves = def_halves(&nir_instr_as_tex(instr)->def);
            if (halves > budget)
               continue;
            budget -= halves;
            instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
            any_marked = true;
         }
      }
   }

   if (!any_marked)
      return false;

   /* Propagate FRAG_SAMPLE_DEPENDENT through phis and pure ALU in forward
    * topological order across the window (DAG, single pass suffices!). */
   for (unsigned i = 0; i < nr_ifs; ++i) {
      nir_block *arm_blks[2] = {
         nir_if_first_then_block(ifs[i]),
         nir_if_first_else_block(ifs[i]),
      };
      for (unsigned a = 0; a < 2; ++a) {
         nir_foreach_instr(instr, arm_blks[a]) {
            if (instr->pass_flags & FRAG_SAMPLE_DEPENDENT)
               continue;
            if (instr->type == nir_instr_type_alu &&
                !nir_foreach_src(instr, src_is_independent, NULL))
               instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
         }
      }
      if (i + 1 < nr_ifs) {
         nir_foreach_instr(instr, top_blocks[i + 1]) {
            if (instr->pass_flags & FRAG_SAMPLE_DEPENDENT)
               continue;
            if ((instr->type == nir_instr_type_alu ||
                 instr->type == nir_instr_type_phi) &&
                !nir_foreach_src(instr, src_is_independent, NULL))
               instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
         }
      }
   }

   /* Lazily initialize def_live_end for defs referenced inside this window. */
   const unsigned gen = ++(*live_gen);
   for (unsigned i = 1; i < nr_ifs; ++i) {
      nir_foreach_instr(instr, top_blocks[i]) {
         if (instr->type != nir_instr_type_alu ||
             !(instr->pass_flags & FRAG_SAMPLE_DEPENDENT))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (def_live_gen[alu->def.index] != gen) {
            def_live_gen[alu->def.index] = gen;
            def_live_end[alu->def.index] =
               compute_def_live_end_in_window(&alu->def, win_end);
         }
         for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
            const nir_def *sd = alu->src[s].src.ssa;
            if (def_uses_gpr(sd) && def_live_gen[sd->index] != gen) {
               def_live_gen[sd->index] = gen;
               def_live_end[sd->index] =
                  compute_def_live_end_in_window(sd, win_end);
            }
         }
      }
   }

   /* Consumers first: walk top_blocks[nr_ifs-1 .. 1] and instructions in
    * reverse so producers follow sunk consumers in one pass. */
   bool progress = false;
   for (unsigned i = nr_ifs - 1; i >= 1; --i) {
      nir_block *from = top_blocks[i];
      nir_foreach_instr_reverse_safe(instr, from) {
         if (instr->type != nir_instr_type_alu ||
             !(instr->pass_flags & FRAG_SAMPLE_DEPENDENT))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);

         nir_block *lca = NULL;
         bool has_unreachable = false;
         nir_foreach_use_including_if(use, &alu->def) {
            nir_block *ub = nir_src_get_block(use);
            if (nir_block_is_unreachable(ub)) {
               has_unreachable = true;
               break;
            }
            lca = nir_dominance_lca(lca, ub);
         }
         if (has_unreachable || !lca)
            continue;

         /* Find the latest top_blocks[t] (i < t <= nr_ifs) that dominates lca. */
         unsigned max_t = 0;
         for (unsigned t = nr_ifs; t > i; --t) {
            if (nir_block_dominates(top_blocks[t], lca)) {
               max_t = t;
               break;
            }
         }
         if (!max_t)
            continue;

         /* Deduplicate GPR sources of `alu`. */
         const nir_def *gpr_srcs[NIR_MAX_VEC_COMPONENTS];
         unsigned nr_gpr_srcs = 0;
         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_inputs; ++s) {
            const nir_def *sd = alu->src[s].src.ssa;
            if (!def_uses_gpr(sd))
               continue;
            bool dup = false;
            for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
               if (gpr_srcs[k] == sd) {
                  dup = true;
                  break;
               }
            }
            if (!dup && nr_gpr_srcs < ARRAY_SIZE(gpr_srcs))
               gpr_srcs[nr_gpr_srcs++] = sd;
         }

         const unsigned def_h = def_uses_gpr(&alu->def) ? def_halves(&alu->def) : 0;

         /* Pick the furthest target top_blocks[t] (down from max_t to i+1)
          * that keeps every intermediate block within `ceiling`. */
         unsigned chosen_t = 0;
         for (unsigned t = max_t; t > i; --t) {
            nir_block *to = top_blocks[t];
            bool fits = true;
            for (unsigned b = from->index + 1; b < to->index; ++b) {
               int new_live = (int)block_live[b] - (int)def_h;
               for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
                  if (b > def_live_end[gpr_srcs[k]->index])
                     new_live += (int)def_halves(gpr_srcs[k]);
               }
               if (new_live > (int)ceiling) {
                  fits = false;
                  break;
               }
            }
            if (fits) {
               chosen_t = t;
               break;
            }
         }

         if (!chosen_t)
            continue;

         nir_block *to = top_blocks[chosen_t];
         assert(nir_block_dominates(from, to));

         /* Update exact per-block live counts and source live ends. */
         for (unsigned b = from->index + 1; b < to->index; ++b) {
            int new_live = (int)block_live[b] - (int)def_h;
            for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
               if (b > def_live_end[gpr_srcs[k]->index])
                  new_live += (int)def_halves(gpr_srcs[k]);
            }
            block_live[b] = new_live > 0 ? (unsigned)new_live : 0u;
         }
         for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
            if (to->index > def_live_end[gpr_srcs[k]->index])
               def_live_end[gpr_srcs[k]->index] = to->index;
         }

         nir_instr_remove(instr);
         nir_instr_insert(nir_after_phis(to), instr);
         progress = true;
      }
   }

   (void)win_start;
   return progress;
}

static bool
collect_and_sink_f2f16_in_list(nir_function_impl *impl, struct exec_list *list,
                               const unsigned *block_live, unsigned ceiling)
{
   bool progress = false;

   /* Recurse into nested CF lists first. */
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= collect_and_sink_f2f16_in_list(impl, &nif->then_list,
                                                    block_live, ceiling);
         progress |= collect_and_sink_f2f16_in_list(impl, &nif->else_list,
                                                    block_live, ceiling);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop))
            progress |= collect_and_sink_f2f16_in_list(impl, &loop->body,
                                                       block_live, ceiling);
      }
   }

   /* Pull `f2f16` out of crossable texture `if`s that belong to a run of >= 2
    * consecutive crossable texture `if`s (every `if` before the last one in
    * each run can overlap with a following texture `if`). */
   struct util_dynarray run = {0};
   util_dynarray_init(&run, NULL);

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (block_blocks_tex_sink(blk)) {
            unsigned n = util_dynarray_num_elements(&run, nir_if *);
            if (n >= 2) {
               nir_if **arr = run.data;
               for (unsigned i = 0; i + 1 < n; ++i)
                  progress |= sink_tex_f2f16_in_if(impl, arr[i], block_live,
                                                   ceiling);
            }
            util_dynarray_clear(&run);
         }
      } else if (node->type == nir_cf_node_if &&
                 is_crossable_tex_if(nir_cf_node_as_if(node), true)) {
         nir_if *nif = nir_cf_node_as_if(node);
         util_dynarray_append(&run, nif);
      } else {
         unsigned n = util_dynarray_num_elements(&run, nir_if *);
         if (n >= 2) {
            nir_if **arr = run.data;
            for (unsigned i = 0; i + 1 < n; ++i)
               progress |=
                  sink_tex_f2f16_in_if(impl, arr[i], block_live, ceiling);
         }
         util_dynarray_clear(&run);
      }
   }

   unsigned n = util_dynarray_num_elements(&run, nir_if *);
   if (n >= 2) {
      nir_if **arr = run.data;
      for (unsigned i = 0; i + 1 < n; ++i)
         progress |= sink_tex_f2f16_in_if(impl, arr[i], block_live, ceiling);
   }

   util_dynarray_fini(&run);
   return progress;
}

static bool
sink_runs_in_list(nir_function_impl *impl, struct exec_list *list,
                  unsigned *block_live, unsigned *def_live_end,
                  unsigned *def_live_gen, unsigned *live_gen, unsigned ceiling)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= sink_runs_in_list(impl, &nif->then_list, block_live,
                                       def_live_end, def_live_gen, live_gen,
                                       ceiling);
         progress |= sink_runs_in_list(impl, &nif->else_list, block_live,
                                       def_live_end, def_live_gen, live_gen,
                                       ceiling);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop))
            progress |= sink_runs_in_list(impl, &loop->body, block_live,
                                          def_live_end, def_live_gen, live_gen,
                                          ceiling);
      }
   }

   nir_if *win_ifs[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS];
   nir_block *win_blocks[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS + 1];
   unsigned nr_ifs = 0;
   nir_block *last_block = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (nr_ifs > 0)
            win_blocks[nr_ifs] = blk;
         if (block_blocks_tex_sink(blk)) {
            if (nr_ifs >= 2)
               progress |=
                  sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                                  def_live_end, def_live_gen, live_gen,
                                  ceiling);
            nr_ifs = 0;
         } else if (nr_ifs == AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS) {
            progress |=
               sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                               def_live_end, def_live_gen, live_gen, ceiling);
            nr_ifs = 0;
         }
         last_block = blk;
      } else if (node->type == nir_cf_node_if && last_block &&
                 is_crossable_tex_if(nir_cf_node_as_if(node), true)) {
         if (nr_ifs == 0)
            win_blocks[0] = last_block;
         win_ifs[nr_ifs++] = nir_cf_node_as_if(node);
      } else {
         if (nr_ifs >= 2)
            progress |=
               sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                               def_live_end, def_live_gen, live_gen, ceiling);
         nr_ifs = 0;
         last_block = NULL;
      }
   }

   if (nr_ifs >= 2)
      progress |= sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                                  def_live_end, def_live_gen, live_gen,
                                  ceiling);

   return progress;
}

static bool
cf_list_has_tex_if(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (is_crossable_tex_if(nif, false) ||
             cf_list_has_tex_if(&nif->then_list) ||
             cf_list_has_tex_if(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop) &&
             cf_list_has_tex_if(&loop->body))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_sink_frag_sample_uses(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_tex_if(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_dominance_lca |
                                    nir_metadata_live_defs);

      void *mem_ctx = ralloc_context(NULL);
      const nir_def **defs =
         rzalloc_array(mem_ctx, const nir_def *, impl->ssa_alloc);
      unsigned *block_live =
         rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
      const unsigned peak_live =
         compute_block_live_halves(impl, defs, block_live);
      const unsigned peak_with_headroom =
         peak_live > AGX_NIR_FRAG_SAMPLE_RA_HEADROOM
            ? peak_live - AGX_NIR_FRAG_SAMPLE_RA_HEADROOM
            : 0u;
      const unsigned ceiling =
         MIN2(MAX2(peak_with_headroom, AGX_NIR_FRAG_SAMPLE_MIN_CEILING),
              AGX_NIR_FRAG_SAMPLE_MAX_CEILING);

      bool f2f16_progress =
         collect_and_sink_f2f16_in_list(impl, &impl->body, block_live, ceiling);
      if (f2f16_progress) {
         (void)nir_progress(true, impl, nir_metadata_control_flow);
         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance |
                                       nir_metadata_dominance_lca |
                                       nir_metadata_live_defs);
         ralloc_free(mem_ctx);
         mem_ctx = ralloc_context(NULL);
         defs = rzalloc_array(mem_ctx, const nir_def *, impl->ssa_alloc);
         block_live = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
         (void)compute_block_live_halves(impl, defs, block_live);
      }

      unsigned *def_live_end =
         ralloc_array(mem_ctx, unsigned, impl->ssa_alloc);
      unsigned *def_live_gen =
         rzalloc_array(mem_ctx, unsigned, impl->ssa_alloc);
      unsigned live_gen = 0;

      bool sink_progress =
         sink_runs_in_list(impl, &impl->body, block_live, def_live_end,
                           def_live_gen, &live_gen, ceiling);

      ralloc_free(mem_ctx);

      progress |= nir_progress(f2f16_progress || sink_progress, impl,
                               nir_metadata_control_flow);
   }

   return progress;
}
