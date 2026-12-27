/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
}

namespace {

static nir_def *
emit_tex2d(nir_builder *b, nir_def *coord, unsigned bit_size, unsigned tex_idx)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = bit_size == 16 ? nir_type_float16 : nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(b, 0.0));
   nir_def_init(&tex->instr, &tex->def, 4, bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_f2f16_in_block(nir_block *blk)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_op op = nir_instr_as_alu(instr)->op;
      if (op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz)
         n++;
   }
   return n;
}

static nir_alu_instr *
emit_f2f16_with_ctrl(nir_builder *b, nir_def *src32, unsigned fp_math_ctrl)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_f2f16);
   alu->fp_math_ctrl = fp_math_ctrl;
   alu->src[0].src = nir_src_for_ssa(src32);
   nir_def_init(&alu->instr, &alu->def, 1, 16);
   nir_builder_instr_insert(b, &alu->instr);
   return alu;
}

static void
emit_frag_out(nir_builder *b, nir_def *out)
{
   nir_store_local_pixel_agx(b, out, nir_imm_intN_t(b, 0xff, 16),
                             nir_undef(b, 2, 16), .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
}

} /* namespace */

/* Consecutive guarded FP16 textures with intervening blend ALU: the blend ALU
 * sinks to the merge block after the last texture `if` in producer-before-
 * consumer order, textures never move, sample-independent ALU stays put, and
 * the pass is idempotent. */
TEST(SinkFragSampleUses, ConsecutiveGuardedFP16TexturesSinkBlendAlu)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guarded_fp16_chain");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *w = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *t[3], *p[3], *blend[3], *indep = nullptr;
   nir_def *acc = nir_imm_float16(&b, 0.25);

   for (unsigned i = 0; i < 3; ++i) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      t[i] = emit_tex2d(&b, uv, 16, i);
      nir_def *ch = nir_channel(&b, t[i], 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      p[i] = nir_if_phi(&b, ch, one);
      blend[i] = nir_ffma(&b, p[i], w, acc);
      acc = blend[i];
      if (i == 0)
         indep = nir_iadd_imm(&b, flags, 7);
   }

   nir_def *out = nir_vec4(&b, acc, acc, acc, nir_u2f16(&b, indep));
   emit_frag_out(&b, out);
   nir_validate_shader(b.shader, "before");

   nir_block *b_t0 = nir_def_block(t[0]);
   nir_block *b_t1 = nir_def_block(t[1]);
   nir_block *b_t2 = nir_def_block(t[2]);
   nir_block *b_indep = nir_def_block(indep);
   nir_block *b_final = nir_def_block(blend[2]);
   ASSERT_NE(nir_def_block(blend[0]), b_final);
   ASSERT_NE(nir_def_block(blend[1]), b_final);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* Textures and sample-independent ALU never move. */
   EXPECT_EQ(nir_def_block(t[0]), b_t0);
   EXPECT_EQ(nir_def_block(t[1]), b_t1);
   EXPECT_EQ(nir_def_block(t[2]), b_t2);
   EXPECT_EQ(nir_def_block(indep), b_indep);

   /* Blend consumers sink to the final merge block in order. */
   EXPECT_EQ(nir_def_block(blend[0]), b_final);
   EXPECT_EQ(nir_def_block(blend[1]), b_final);
   EXPECT_EQ(nir_def_block(blend[2]), b_final);

   int pos0 = -1, pos1 = -1, pos2 = -1, idx = 0;
   nir_foreach_instr(instr, b_final) {
      if (instr == nir_def_instr(blend[0]))
         pos0 = idx;
      if (instr == nir_def_instr(blend[1]))
         pos1 = idx;
      if (instr == nir_def_instr(blend[2]))
         pos2 = idx;
      idx++;
   }
   EXPECT_GE(pos0, 0);
   EXPECT_LT(pos0, pos1);
   EXPECT_LT(pos1, pos2);

   /* Idempotent on second run. */
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Nested-if recursion: a guarded texture chain inside an outer `if` arm also
 * sinks its intervening blend ALU. */
TEST(SinkFragSampleUses, NestedIfChainSinksInsideThenArm)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "nested_guarded_chain");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *zero = nir_imm_float16(&b, 0.0);
   nir_def *half = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *blend0 = nullptr;
   nir_def *blend1 = nullptr;

   nir_push_if(&b, nir_ine_imm(&b, flags, 0));
   {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
      nir_def *c0 = nir_channel(&b, t0, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, c0, half);
      blend0 = nir_fmul_imm(&b, p0, 2.0);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
      nir_def *c1 = nir_channel(&b, t1, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, c1, one);
      blend1 = nir_fadd(&b, blend0, p1);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, blend1, zero);

   emit_frag_out(&b, nir_vec4(&b, res, res, res, res));
   nir_validate_shader(b.shader, "before");

   nir_block *b_blend1 = nir_def_block(blend1);
   ASSERT_NE(nir_def_block(blend0), b_blend1);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");
   EXPECT_EQ(nir_def_block(blend0), b_blend1);

   ralloc_free(b.shader);
}

/* Under DenormPreserve 16, guarded 32-bit texture samples end with `f2f16`
 * feeding a merge phi whose fallback is a lossless FP16 constant (+0.0, -0.0,
 * or normal finite) or undef. The pass pulls `f2f16` out of the `then` arm
 * (preserving fp_math_ctrl) and sinks both `f2f16` and downstream blend ALU
 * past subsequent guarded texture `if`s. */
TEST(SinkFragSampleUses, DenormPreserveF2f16PhiSinking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "f2f16_phi_sink");
   b.shader->info.io_lowered = true;
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);

   const unsigned ctrl = nir_fp_exact | nir_fp_preserve_inf;
   const uint16_t fallbacks[3] = {
      _mesa_float_to_half(1.0f),
      0x8000u, /* -0.0h: exact roundtrip */
      _mesa_float_to_half(0.5f),
   };

   nir_block *then_blks[3];
   nir_def *blends[3];
   nir_def *acc = nir_imm_float16(&b, 0.0);

   for (unsigned i = 0; i < 3; ++i) {
      nir_def *fb =
         (i == 2) ? nir_undef(&b, 1, 16) : nir_imm_intN_t(&b, fallbacks[i], 16);
      nir_if *nif =
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      then_blks[i] = nir_if_first_then_block(nif);
      nir_def *t = emit_tex2d(&b, uv, 32, i);
      nir_alu_instr *conv =
         emit_f2f16_with_ctrl(&b, nir_channel(&b, t, 0), ctrl);
      nir_push_else(&b, nif);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, &conv->def, fb);
      blends[i] = nir_fadd(&b, acc, p);
      acc = blends[i];
   }

   emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
   nir_validate_shader(b.shader, "before");

   nir_block *final_merge = nir_def_block(blends[2]);
   EXPECT_EQ(count_f2f16_in_block(then_blks[0]), 1u);
   EXPECT_EQ(count_f2f16_in_block(then_blks[1]), 1u);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* First two `then` arms no longer stall on f2f16 before exiting. */
   EXPECT_EQ(count_f2f16_in_block(then_blks[0]), 0u);
   EXPECT_EQ(count_f2f16_in_block(then_blks[1]), 0u);

   /* Both pulled f2f16s and intervening blend ALU sunk to final_merge, with
    * fp_math_ctrl preserved on every pulled f2f16. */
   EXPECT_EQ(nir_def_block(blends[0]), final_merge);
   EXPECT_EQ(nir_def_block(blends[1]), final_merge);
   unsigned preserved_f2f16 = 0;
   nir_foreach_instr(instr, final_merge) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_f2f16) {
         EXPECT_EQ(alu->fp_math_ctrl, ctrl);
         preserved_f2f16++;
      }
   }
   EXPECT_EQ(preserved_f2f16, 2u);

   ralloc_free(b.shader);
}

/* Negative controls for f2f16 phi sinking: subnormal, Inf, and NaN FP16
 * fallback constants must NOT be widened/roundtripped, and textures that
 * already have another intra-`then` consumer must keep their `f2f16` in place. */
TEST(SinkFragSampleUses, RejectsNonRoundtripF16FallbackAndIntraThenConsumers)
{
   const uint16_t unsafe_consts[] = {
      0x0001u, /* FP16 subnormal */
      0x7c00u, /* +Inf */
      0x7e00u, /* qNaN */
   };

   for (uint16_t bad_h : unsafe_consts) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "unsafe_f16_fb");
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *bad_imm = nir_imm_intN_t(&b, bad_h, 16);
      nir_def *one = nir_imm_float16(&b, 1.0);

      nir_if *if0 = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_block *then0 = nir_if_first_then_block(if0);
      nir_def *t0 = emit_tex2d(&b, uv, 32, 0);
      nir_alu_instr *c0 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t0, 0), 0);
      nir_push_else(&b, if0);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &c0->def, bad_imm);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 32, 1);
      nir_alu_instr *c1 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t1, 0), 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, &c1->def, one);

      nir_def *res = nir_fadd(&b, p0, p1);
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after unsafe_h");
      EXPECT_EQ(count_f2f16_in_block(then0), 1u) << "bad_h=0x" << std::hex << bad_h;

      ralloc_free(b.shader);
   }

   /* Extra intra-then consumer of the texture prevents f2f16 hoisting. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "extra_then_use");
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *zero32 = nir_imm_float(&b, 0.0);

      nir_if *if0 = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_block *then0 = nir_if_first_then_block(if0);
      nir_def *t0 = emit_tex2d(&b, uv, 32, 0);
      nir_alu_instr *c0 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t0, 0), 0);
      nir_def *extra = nir_fadd_imm(&b, nir_channel(&b, t0, 1), 1.0);
      nir_push_else(&b, if0);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &c0->def, one);
      nir_def *p0_e = nir_if_phi(&b, extra, zero32);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 32, 1);
      nir_alu_instr *c1 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t1, 0), 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, &c1->def, one);

      nir_def *res = nir_fadd(&b, nir_fadd(&b, p0, p1), nir_f2f16(&b, p0_e));
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after extra_then_use");
      EXPECT_EQ(count_f2f16_in_block(then0), 1u);

      ralloc_free(b.shader);
   }
}

/* A `demote_if` BEFORE the first texture `if` does NOT stop the window from
 * overlapping subsequent texture `if`s, while a `demote_if` BETWEEN two
 * texture `if`s splits the window so consumers do not cross it. */
TEST(SinkFragSampleUses, SideEffectDemoteSplitsWindow)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "demote_window_split");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   /* Preceding demote_if in block 0 (before first tex if). */
   nir_demote_if(&b, nir_ieq_imm(&b, flags, 0));

   /* Window A: two guarded textures that SHOULD overlap. */
   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);
   nir_def *alu0 = nir_fmul_imm(&b, p0, 2.0);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *c1 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, c1, one);
   nir_def *alu1 = nir_fadd(&b, alu0, p1);

   /* Mid-window demote_if splits the window here. */
   nir_demote_if(&b, nir_flt_imm(&b, alu1, 0.0));

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0));
   nir_def *t2 = emit_tex2d(&b, uv, 16, 2);
   nir_def *c2 = nir_channel(&b, t2, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, c2, one);
   nir_def *alu2 = nir_fadd(&b, alu1, p2);

   emit_frag_out(&b, nir_vec4(&b, alu2, alu2, alu2, alu2));
   nir_validate_shader(b.shader, "before");

   nir_block *b_alu1 = nir_def_block(alu1);
   nir_block *b_alu2 = nir_def_block(alu2);
   ASSERT_NE(nir_def_block(alu0), b_alu1);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* alu0 sinks across if1 into b_alu1 (before the mid-window demote_if),
    * while alu1 stays in b_alu1 and does NOT cross demote_if into b_alu2. */
   EXPECT_EQ(nir_def_block(alu0), b_alu1);
   EXPECT_EQ(nir_def_block(alu1), b_alu1);
   EXPECT_NE(nir_def_block(alu1), b_alu2);

   ralloc_free(b.shader);
}

/* Pressure ceiling negative control: when live register pressure across the
 * window already exceeds the 120-half ceiling, sinking refuses to increase
 * pressure further. */
TEST(SinkFragSampleUses, PressureCeilingBoundsSinking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "high_pressure_no_sink");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   /* Keep 64 independent 32-bit GPR values (128 halves > 120 ceiling) live
    * across the entire texture window. */
   nir_def *live[64];
   for (unsigned i = 0; i < 64; ++i)
      live[i] = nir_fadd_imm(&b, nir_channel(&b, uv, 0), (double)(i + 1));

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_def *c1 = nir_channel(&b, t0, 1);
   nir_def *c2 = nir_channel(&b, t0, 2);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);
   nir_def *p1 = nir_if_phi(&b, c1, one);
   nir_def *p2 = nir_if_phi(&b, c2, one);
   /* Compresses 3 half sources into 1 half output: sinking would add +2 net
    * halves across if1 while block_live is already > 120. */
   nir_def *sum0 = nir_fadd(&b, nir_fadd(&b, p0, p1), p2);
   nir_block *orig_sum0_blk = nir_def_block(sum0);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *d0 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *q0 = nir_if_phi(&b, d0, one);

   nir_def *live_sum = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 64; ++i)
      live_sum = nir_fadd(&b, live_sum, live[i]);

   nir_def *out_val = nir_fadd(&b, nir_fadd(&b, sum0, q0), nir_f2f16(&b, live_sum));
   emit_frag_out(&b, nir_vec4(&b, out_val, out_val, out_val, out_val));
   nir_validate_shader(b.shader, "before");

   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   EXPECT_EQ(nir_def_block(sum0), orig_sum0_blk);

   ralloc_free(b.shader);
}
