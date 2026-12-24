/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "agx3_compose/agx3_compose.h"
#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "util/bfloat.h"
#include "util/float8.h"
#include "util/half_float.h"
#include "util/u_math.h"
}

namespace {

/* With rtz32 the shader requests RoundingModeRTZ(32), and the f32 RTZ lowering
 * the compiler runs after agx_nir_lower_float8 is applied too. */
static uint32_t
eval_fp8_unop(nir_op op, uint32_t input, unsigned src_bits, unsigned dst_bits,
              bool rtz32 = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_eval");
   if (rtz32) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   }
   nir_def *src = nir_imm_intN_t(&b, input, src_bits);
   nir_def *res = nir_build_alu1(&b, op, src);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out,
      dst_bits == 8 ? glsl_uint8_t_type() : glsl_uint_type(), "out");
   nir_store_var(&b, out, res, 1);

   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8");
   /* Must not optimize away what the lowering does about NaNs. */
   nir_opt_algebraic(b.shader);
   if (rtz32)
      agx_nir_lower_fp32_rtz(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint32_t folded = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv) {
            folded = dst_bits == 8 ? cv[0].u8 : cv[0].u32;
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return folded;
}

static bool
is_f16_nan(uint16_t bits)
{
   return (bits & 0x7fffu) > 0x7c00u;
}

/* With ftz16 the shader requests DenormFlushToZero(16), and the FP16 flush
 * the compiler runs after agx_nir_lower_float8 is applied too. */
static uint16_t
eval_fp8_to_f16(nir_op fp8_op, nir_op f16_op, uint8_t input,
                bool ftz16 = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_to_f16_eval");
   if (ftz16) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   }
   nir_def *src = nir_imm_intN_t(&b, input, 8);
   nir_def *f32 = nir_build_alu1(&b, fp8_op, src);
   nir_def *res = nir_build_alu1(&b, f16_op, f32);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_uint16_t_type(), "out");
   nir_store_var(&b, out, res, 1);

   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8 fp16");

   /* Ensure direct FP8->FP16 lowering fused away both f2f16 and 32-bit widening. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         EXPECT_NE(op, nir_op_f2f16);
         EXPECT_NE(op, nir_op_f2f16_rtne);
         EXPECT_NE(op, nir_op_f2f16_rtz);
         EXPECT_NE(op, nir_op_u2u32);
      }
   }

   if (ftz16)
      agx_nir_lower_fp16_ftz(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint16_t folded = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv) {
            folded = cv[0].u16;
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return folded;
}

static bool
is_f32_nan(uint32_t bits)
{
   return (bits & 0x7fffffffu) > 0x7f800000u;
}

static bool
is_e4m3_nan(uint8_t bits)
{
   return (bits & 0x7fu) == 0x7fu;
}

static bool
is_e5m2_nan(uint8_t bits)
{
   return (bits & 0x7fu) > 0x7cu;
}

static const struct glsl_type *
make_cmat(unsigned size, enum glsl_base_type base, enum glsl_cmat_use use)
{
   struct glsl_cmat_description desc = {};
   desc.rows = size;
   desc.cols = size;
   desc.element_type = base;
   desc.scope = SCOPE_SUBGROUP;
   desc.use = use;
   return glsl_cmat_type(&desc);
}

} /* namespace */

TEST(AGXFloat8, E4M3ToFloatAll256)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t got = eval_fp8_unop(nir_op_e4m3fn2f, i, 8, 32);
      uint32_t exp = fui(_mesa_e4m3fn_to_float(i));
      if (is_f32_nan(exp))
         EXPECT_TRUE(is_f32_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E5M2ToFloatAll256)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t got = eval_fp8_unop(nir_op_e5m22f, i, 8, 32);
      uint32_t exp = fui(_mesa_e5m2_to_float(i));
      if (is_f32_nan(exp))
         EXPECT_TRUE(is_f32_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }
   glsl_type_singleton_decref();
}

/* Every E4M3FN value, its subnormals included, converts exactly whether the
 * shader preserves FP16 denorms or flushes them. */
TEST(AGXFloat8, E4M3ToFloat16All256)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   for (bool ftz16 : {false, true}) {
      for (nir_op f16_op : ops) {
         for (unsigned i = 0; i < 256; ++i) {
            uint16_t got = eval_fp8_to_f16(nir_op_e4m3fn2f, f16_op, i, ftz16);
            uint16_t exp = _mesa_float_to_half(_mesa_e4m3fn_to_float(i));
            if (is_f16_nan(exp))
               EXPECT_TRUE(is_f16_nan(got))
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
            else
               EXPECT_EQ(got, exp)
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
         }
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E5M2ToFloat16All256)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   for (bool ftz16 : {false, true}) {
      for (nir_op f16_op : ops) {
         for (unsigned i = 0; i < 256; ++i) {
            uint16_t got = eval_fp8_to_f16(nir_op_e5m22f, f16_op, i, ftz16);
            uint16_t exp = _mesa_float_to_half(_mesa_e5m2_to_float(i));
            if (ftz16 && (exp & 0x7c00u) == 0)
               exp &= 0x8000u;
            if (is_f16_nan(exp))
               EXPECT_TRUE(is_f16_nan(got))
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
            else
               EXPECT_EQ(got, exp)
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
         }
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, FloatToE4M3RoundTripAndBorders)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t fbits = fui(_mesa_e4m3fn_to_float(i));
      uint8_t got = eval_fp8_unop(nir_op_f2e4m3fn, fbits, 32, 8);
      uint8_t exp = _mesa_float_to_e4m3fn(uif(fbits));
      if (is_e4m3_nan(exp))
         EXPECT_TRUE(is_e4m3_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }

   const uint32_t borders[] = {
      0x00000000, 0x80000000,
      0x3a800000, 0x3a800001, 0xba800000, 0xba800001,
      0x3b3fffff, 0x3b400000, 0x3ba00000, 0x3ba00001,
      0x3c700000, 0xbc700000, 0x4017ffff, 0x40180000,
      0x40080000, 0x40080001, 0x43e00000, 0xc3e00000,
      0x43e80000, 0x43e80001, 0xc3e80000, 0xc3e80001,
      0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
   };
   for (uint32_t bits : borders) {
      uint8_t got = eval_fp8_unop(nir_op_f2e4m3fn, bits, 32, 8);
      uint8_t exp = _mesa_float_to_e4m3fn(uif(bits));
      if (is_e4m3_nan(exp))
         EXPECT_TRUE(is_e4m3_nan(got)) << std::hex << bits;
      else
         EXPECT_EQ(got, exp) << std::hex << bits;

      uint8_t got_sat = eval_fp8_unop(nir_op_f2e4m3fn_sat, bits, 32, 8);
      uint8_t exp_sat = _mesa_float_to_e4m3fn_sat(uif(bits));
      if (is_e4m3_nan(exp_sat))
         EXPECT_TRUE(is_e4m3_nan(got_sat)) << "sat " << std::hex << bits;
      else
         EXPECT_EQ(got_sat, exp_sat) << "sat " << std::hex << bits;
   }
   glsl_type_singleton_decref();
}

/* Rounding changes its mind at the E4M3 values and half way between them. */
TEST(AGXFloat8, FloatToE4M3Rounds)
{
   glsl_type_singleton_init_or_ref();
   std::vector<uint32_t> inputs = {1, 0x7fffff, 0x800000, 0x7f7fffff};
   for (unsigned i = 0; i < 0x7f; ++i) {
      const float value = _mesa_e4m3fn_to_float(i);
      const float next = i == 0x7e ? 480.0f : _mesa_e4m3fn_to_float(i + 1);
      for (float at : {value, (value + next) / 2}) {
         for (uint32_t bits : {fui(at) - 1, fui(at), fui(at) + 1})
            inputs.push_back(bits & 0x7fffffff);
      }
   }
   for (uint32_t bits : {0x43f00000u, 0x44000000u, 0x7f800000u, 0x7f800001u})
      inputs.push_back(bits);

   const nir_op ops[] = {nir_op_f2e4m3fn, nir_op_f2e4m3fn_sat,
                         nir_op_f2e4m3fn_satfn};
   for (nir_op op : ops) {
      for (bool rtz32 : {false, true}) {
         for (uint32_t input : inputs) {
            for (uint32_t bits : {input, input | 0x80000000u}) {
               const unsigned got = eval_fp8_unop(op, bits, 32, 8, rtz32);
               unsigned exp = op == nir_op_f2e4m3fn
                                 ? _mesa_float_to_e4m3fn(uif(bits))
                                 : _mesa_float_to_e4m3fn_sat(uif(bits));
               if (op == nir_op_f2e4m3fn_satfn && input == 0x7f800000u)
                  exp |= 0x7f;
               /* The sign of a NaN does not matter. */
               const unsigned mask = is_e4m3_nan(exp) ? 0x7f : 0xff;
               EXPECT_EQ(got & mask, exp & mask)
                  << nir_op_infos[op].name << " rtz32=" << rtz32 << std::hex
                  << " " << bits;
            }
         }
      }
   }
   glsl_type_singleton_decref();
}

/* e4m3fn2f(op(x)) through agx_nir_lower_float8; *fused is whether the FP8
 * encoding of x is gone from the lowered shader. With rtz32 the shader
 * requests RoundingModeRTZ(32), and the f32 RTZ lowering the compiler runs
 * after agx_nir_lower_float8 is applied too. With inf_fixup, x goes through
 * isinf(x) ? NaN : x first, as vkd3d-proton emits it, and nir_opt_algebraic
 * runs before the lowering; the fix-up must be gone too. */
static uint32_t
eval_e4m3fn_round_trip(nir_op op, uint32_t input, bool *fused,
                       bool rtz32 = false, bool inf_fixup = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_round_trip_eval");
   if (rtz32) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   }
   nir_variable *in = nir_local_variable_create(b.impl, glsl_uint_type(), "in");
   nir_store_var(&b, in, nir_imm_int(&b, input), 1);
   nir_def *x = nir_load_var(&b, in);
   if (inf_fixup) {
      nir_def *inf = nir_feq_imm(&b, nir_fabs(&b, x), INFINITY);
      x = nir_bcsel(&b, inf, nir_imm_int(&b, 0x7fc00000), x);
   }
   nir_def *res = nir_e4m3fn2f(&b, nir_build_alu1(&b, op, x));
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_uint_type(), "out");
   nir_store_var(&b, out, res, 1);

   if (inf_fixup)
      nir_opt_algebraic(b.shader);
   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8");
   nir_opt_dce(b.shader);
   *fused = true;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             (nir_instr_as_alu(instr)->def.bit_size == 8 ||
              nir_instr_as_alu(instr)->op == nir_op_feq))
            *fused = false;
      }
   }
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_copy_prop(b.shader);
   if (rtz32)
      agx_nir_lower_fp32_rtz(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint32_t folded = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv =
            nir_src_as_const_value(nir_instr_as_intrinsic(instr)->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv)
            folded = cv[0].u32;
      }
   }
   ralloc_free(b.shader);
   return folded;
}

/* A value converted to E4M3FN only to be read back as f32 (a quantized
 * activation that the next layer multiplies) is rounded without the FP8
 * encoding, to the same bits as the two conversions. Under
 * RoundingModeRTZ(32) the conversions still round to nearest even. */
TEST(AGXFloat8, E4M3RoundTripFused)
{
   glsl_type_singleton_init_or_ref();
   std::vector<uint32_t> inputs = {
      0x00000000, 0x00000001, 0x007fffff, 0x00800000, 0x3a7fffff,
      0x3a800000, 0x3a800001, 0x3b3fffff, 0x3b400000, 0x3b400001,
      0x3ba00000, 0x3ba00001, 0x3c6fffff, 0x3c700000, 0x3c7fffff,
      0x3c800000, 0x3c87ffff, 0x3c880000, 0x3c980000, 0x3fffffff,
      0x40080000, 0x40180000, 0x43dfffff, 0x43e00000, 0x43e7ffff,
      0x43e80000, 0x43e80001, 0x43f00000, 0x47000000, 0x7f7fffff,
      0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
   };
   /* Every rounding region from below half the smallest subnormal to past
    * the largest normal: each mantissa step of the FP8 grid, its halfway
    * point and both neighbours of it. */
   for (uint32_t e = 114; e <= 136; ++e) {
      for (uint32_t m = 0; m < 16; ++m) {
         uint32_t base = (e << 23) | (m << 19);
         for (int32_t d : {-1, 0, 1})
            inputs.push_back(base + d);
         for (int32_t d : {-1, 0, 1})
            inputs.push_back(base + 0x40000 + d);
      }
   }
   const nir_op ops[] = {nir_op_f2e4m3fn, nir_op_f2e4m3fn_sat,
                         nir_op_f2e4m3fn_satfn};
   for (uint32_t mag : inputs) {
      for (uint32_t sign : {0u, 0x80000000u}) {
         uint32_t bits = mag | sign;
         float f = uif(bits);
         for (nir_op op : ops) {
            for (bool rtz32 : {false, true}) {
               uint8_t fp8 = op == nir_op_f2e4m3fn       ? _mesa_float_to_e4m3fn(f)
                             : op == nir_op_f2e4m3fn_sat ? _mesa_float_to_e4m3fn_sat(f)
                             : std::isinf(f)             ? 0x7f | (sign >> 24)
                                                         : _mesa_float_to_e4m3fn_sat(f);
               uint32_t exp = fui(_mesa_e4m3fn_to_float(fp8));
               bool fused;
               uint32_t got = eval_e4m3fn_round_trip(op, bits, &fused, rtz32);
               EXPECT_EQ(fused, !rtz32)
                  << nir_op_infos[op].name << std::hex << " " << bits;
               if (is_f32_nan(exp))
                  EXPECT_TRUE(is_f32_nan(got)) << nir_op_infos[op].name
                                               << " rtz32=" << rtz32 << std::hex
                                               << " " << bits;
               else
                  EXPECT_EQ(got, exp) << nir_op_infos[op].name << " rtz32=" << rtz32
                                      << std::hex << " " << bits;
            }
         }

         /* f2e4m3fn_sat behind the infinity fix-up rounds as _satfn. */
         uint8_t fp8 = std::isinf(f) ? 0x7f : _mesa_float_to_e4m3fn_sat(f);
         uint32_t exp = fui(_mesa_e4m3fn_to_float(fp8));
         bool fused;
         uint32_t got =
            eval_e4m3fn_round_trip(nir_op_f2e4m3fn_sat, bits, &fused, false,
                                   true);
         EXPECT_TRUE(fused) << "inf fix-up " << std::hex << bits;
         if (is_f32_nan(exp))
            EXPECT_TRUE(is_f32_nan(got)) << "inf fix-up " << std::hex << bits;
         else
            EXPECT_EQ(got, exp) << "inf fix-up " << std::hex << bits;
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, FloatToE5M2RoundTripAndBorders)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t fbits = fui(_mesa_e5m2_to_float(i));
      uint8_t got = eval_fp8_unop(nir_op_f2e5m2, fbits, 32, 8);
      uint8_t exp = _mesa_float_to_e5m2(uif(fbits));
      if (is_e5m2_nan(exp))
         EXPECT_TRUE(is_e5m2_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }

   const uint32_t borders[] = {
      0x00000000, 0x80000000,
      0x37000000, 0x37000001, 0xb7000000, 0xb7000001,
      0x37bfffff, 0x37c00000, 0x38200000, 0x38200001,
      0x38600000, 0xb8600000, 0x402fffff, 0x40300000,
      0x40100000, 0x40100001, 0x47600000, 0xc7600000,
      0x476fffff, 0x47700000, 0xc76fffff, 0xc7700000,
      0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
   };
   for (uint32_t bits : borders) {
      uint8_t got = eval_fp8_unop(nir_op_f2e5m2, bits, 32, 8);
      uint8_t exp = _mesa_float_to_e5m2(uif(bits));
      if (is_e5m2_nan(exp))
         EXPECT_TRUE(is_e5m2_nan(got)) << std::hex << bits;
      else
         EXPECT_EQ(got, exp) << std::hex << bits;

      uint8_t got_sat = eval_fp8_unop(nir_op_f2e5m2_sat, bits, 32, 8);
      uint8_t exp_sat = _mesa_float_to_e5m2_sat(uif(bits));
      if (is_e5m2_nan(exp_sat))
         EXPECT_TRUE(is_e5m2_nan(got_sat)) << "sat " << std::hex << bits;
      else
         EXPECT_EQ(got_sat, exp_sat) << "sat " << std::hex << bits;
   }
   glsl_type_singleton_decref();
}

namespace {

/* A shader whose inputs the lowering cannot see through. What it leaves is
 * evaluated with the constant expressions of its instructions. */
class float8_shader {
 public:
   nir_builder b;

   float8_shader()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "float8_agx3c");
   }

   ~float8_shader()
   {
      ralloc_free(b.shader);
   }

   nir_def *input(uint32_t bits, unsigned bit_size = 32)
   {
      nir_variable *var =
         nir_local_variable_create(b.impl, glsl_uintN_t_type(bit_size), "in");
      nir_store_var(&b, var, nir_imm_intN_t(&b, bits, bit_size), 1);
      return nir_load_var(&b, var);
   }

   void output(nir_def *def)
   {
      const struct glsl_type *type =
         glsl_vector_type(glsl_get_base_type(glsl_uintN_t_type(def->bit_size)),
                          def->num_components);
      nir_variable *var =
         nir_variable_create(b.shader, nir_var_shader_out, type, "out");
      nir_store_var(&b, var, def, nir_component_mask(def->num_components));
   }

   /* The AGX3C lowering, then the general one, as in agx_compile.c. Returns
    * the names of what the first one leaves for the second. */
   std::string lower()
   {
      EXPECT_TRUE(agx_nir_lower_float8_agx3c(b.shader));
      nir_validate_shader(b.shader, "after agx_nir_lower_float8_agx3c");
      std::string left;
      for_each_alu([&](nir_alu_instr *alu) {
         switch (alu->op) {
         case nir_op_e4m3fn2f:
         case nir_op_e5m22f:
         case nir_op_f2e4m3fn:
         case nir_op_f2e4m3fn_sat:
         case nir_op_f2e4m3fn_satfn:
         case nir_op_f2e5m2:
         case nir_op_f2e5m2_sat:
            left += nir_op_infos[alu->op].name;
            break;
         default:
            break;
         }
      });
      agx_nir_lower_float8(b.shader);
      nir_validate_shader(b.shader, "after agx_nir_lower_float8");
      nir_opt_dce(b.shader);
      return left;
   }

   /* How many instructions have a name that starts with prefix */
   unsigned count(const char *prefix)
   {
      unsigned n = 0;
      for_each_alu([&](nir_alu_instr *alu) {
         n += !strncmp(nir_op_infos[alu->op].name, prefix, strlen(prefix));
      });
      return n;
   }

   /* Whether each pack reads values that were fp16 right before */
   bool packs_halves()
   {
      bool halves = true;
      for_each_alu([&](nir_alu_instr *alu) {
         if (strncmp(nir_op_infos[alu->op].name, "pack_e", 6))
            return;
         for (unsigned i = 0; i < 2; ++i) {
            const nir_scalar src =
               nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
            halves &= nir_scalar_is_alu(src) &&
                      nir_scalar_alu_op(src) == nir_op_f2f32;
         }
      });
      return halves;
   }

   /* How many values unpack_* instructions read */
   unsigned count_unpacked()
   {
      std::vector<nir_def *> defs;
      for_each_alu([&](nir_alu_instr *alu) {
         if (strncmp(nir_op_infos[alu->op].name, "unpack_e", 8))
            return;
         for (nir_def *def : defs)
            if (def == alu->src[0].src.ssa)
               return;
         defs.push_back(alu->src[0].src.ssa);
      });
      return defs.size();
   }

   /* The only load from memory */
   nir_intrinsic_instr *load()
   {
      nir_intrinsic_instr *found = NULL;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global ||
                intr->intrinsic == nir_intrinsic_load_shared) {
               EXPECT_EQ(found, nullptr);
               found = intr;
            }
         }
      }
      return found;
   }

   std::vector<uint32_t> fold()
   {
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_constant_folding(b.shader);

      std::vector<uint32_t> values;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_store_deref)
               continue;
            nir_src src = nir_instr_as_intrinsic(instr)->src[1];
            EXPECT_TRUE(nir_src_is_const(src));
            for (unsigned i = 0;
                 nir_src_is_const(src) && i < nir_src_num_components(src); ++i)
               values.push_back(nir_src_comp_as_uint(src, i));
         }
      }
      return values;
   }

 private:
   void for_each_alu(const std::function<void(nir_alu_instr *)> &fn)
   {
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu)
               fn(nir_instr_as_alu(instr));
         }
      }
   }
};

struct rounding {
   nir_op op;
   bool e5m2;
   bool saturates;
   const char *pack;
   /* The instruction saturates finite values only. */
   bool clamps_infinity;
};

static const struct rounding roundings[] = {
   {nir_op_f2e4m3fn, false, false, "pack_e4m3fn_2x8", false},
   {nir_op_f2e4m3fn_sat, false, true, "pack_e4m3fn_satfn_2x8", true},
   {nir_op_f2e4m3fn_satfn, false, true, "pack_e4m3fn_satfn_2x8", false},
   {nir_op_f2e5m2, true, false, "pack_e5m2_2x8", false},
   {nir_op_f2e5m2_sat, true, true, "pack_e5m2_satfn_2x8", true},
};

static uint8_t
round_reference(const struct rounding &r, uint32_t bits)
{
   const float f = uif(bits);
   if (r.op == nir_op_f2e4m3fn_satfn && std::isinf(f))
      return 0x7f;
   if (r.e5m2)
      return r.saturates ? _mesa_float_to_e5m2_sat(f) : _mesa_float_to_e5m2(f);
   return r.saturates ? _mesa_float_to_e4m3fn_sat(f) : _mesa_float_to_e4m3fn(f);
}

static void
expect_byte(const struct rounding &r, uint32_t input, uint8_t got)
{
   const uint8_t want = round_reference(r, input);
   if (r.e5m2 ? is_e5m2_nan(want) : is_e4m3_nan(want)) {
      EXPECT_TRUE(r.e5m2 ? is_e5m2_nan(got) : is_e4m3_nan(got))
         << nir_op_infos[r.op].name << std::hex << " " << input;
   } else {
      EXPECT_EQ(got, want) << nir_op_infos[r.op].name << std::hex << " "
                           << input;
   }
}

static uint32_t
widen_reference(bool e5m2, uint8_t byte)
{
   return fui(e5m2 ? _mesa_e5m2_to_float(byte) : _mesa_e4m3fn_to_float(byte));
}

/* Each step of both FP8 grids, the points halfway between them and their
 * neighbours, from below the smallest subnormal to past the largest value,
 * with infinities, NaNs and fp32 subnormals. */
static std::vector<uint32_t>
rounding_inputs()
{
   std::vector<uint32_t> inputs = {
      0x00000000, 0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff,
      0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
   };
   for (uint32_t e = 108; e <= 144; ++e) {
      for (uint32_t m = 0; m < 16; ++m) {
         for (int32_t d : {-1, 0, 1})
            inputs.push_back(((e << 23) | (m << 19)) + d);
      }
   }
   const size_t n = inputs.size();
   for (size_t i = 0; i < n; ++i)
      inputs.push_back(inputs[i] | 0x80000000u);
   return inputs;
}

} /* namespace */

/* Every encoding in every byte of a word, however the byte is cut out, to
 * fp32, bfloat16 and fp16. E5M2 to fp16 stays the shift it is. */
TEST(AGXFloat8, AGX3CWidensEveryEncoding)
{
   glsl_type_singleton_init_or_ref();
   for (bool e5m2 : {false, true}) {
      for (nir_op narrow : {nir_num_opcodes, nir_op_f2bf, nir_op_f2f16}) {
         for (unsigned form = 0; form < 4; ++form) {
            for (unsigned byte = 0; byte < 4; ++byte) {
               for (unsigned i = 0; i < 256; i += form ? 51 : 1) {
                  /* The bytes beside it differ in every bit. */
                  const uint32_t word =
                     (0x01010101u * (uint8_t)~i) ^ (0xffu << (8 * byte));
                  float8_shader s;
                  nir_def *x;
                  switch (form) {
                  case 0:
                     x = nir_channel(
                        &s.b, nir_unpack_32_4x8(&s.b, s.input(word)), byte);
                     break;
                  case 1:
                     x = nir_u2u8(&s.b,
                                  nir_ushr_imm(&s.b, s.input(word), 8 * byte));
                     break;
                  case 2:
                     x = nir_u2u8(
                        &s.b, nir_ushr_imm(
                                 &s.b, s.input(word >> (16 * (byte / 2)), 16),
                                 8 * (byte % 2)));
                     break;
                  default:
                     x = s.input(i, 8);
                     break;
                  }
                  nir_def *def = nir_build_alu1(
                     &s.b, e5m2 ? nir_op_e5m22f : nir_op_e4m3fn2f, x);
                  if (narrow != nir_num_opcodes)
                     def = nir_build_alu1(&s.b, narrow, def);
                  s.output(def);

                  SCOPED_TRACE(testing::Message()
                               << (e5m2 ? "e5m2 " : "e4m3 ") << i << " byte "
                               << byte << " form " << form << " narrow "
                               << narrow);
                  const uint32_t f32 = widen_reference(e5m2, i);
                  uint32_t want = f32;
                  bool nan = is_f32_nan(f32);

                  if (e5m2 && narrow == nir_op_f2f16) {
                     /* Nothing for the native lowering to do */
                     EXPECT_FALSE(agx_nir_lower_float8_agx3c(s.b.shader));
                     EXPECT_TRUE(agx_nir_lower_float8(s.b.shader));
                     nir_opt_dce(s.b.shader);
                     EXPECT_EQ(s.count("unpack_e"), 0u);
                  } else {
                     EXPECT_EQ(s.lower(), "");
                     EXPECT_EQ(s.count("unpack_e"), 1u);
                     EXPECT_EQ(s.count("f2bf"), 0u);
                  }

                  const std::vector<uint32_t> got = s.fold();
                  ASSERT_EQ(got.size(), 1u);
                  if (narrow == nir_op_f2f16) {
                     want = _mesa_float_to_half(uif(f32));
                     nan &= is_f16_nan(got[0]);
                  } else if (narrow == nir_op_f2bf) {
                     want = _mesa_float_to_bfloat16_bits_rte(uif(f32));
                     /* The widening is exact: nothing is lost in 16 bits. */
                     EXPECT_EQ(want << 16, is_f32_nan(f32) ? want << 16 : f32);
                     nan &= (got[0] & 0x7fff) > 0x7f80;
                  } else {
                     nan &= is_f32_nan(got[0]);
                  }
                  if (is_f32_nan(f32))
                     EXPECT_TRUE(nan);
                  else
                     EXPECT_EQ(got[0], want);
               }
            }
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Two neighbouring bytes take one instruction and keep their places. */
TEST(AGXFloat8, AGX3CRoundsPairs)
{
   glsl_type_singleton_init_or_ref();
   const std::vector<uint32_t> inputs = rounding_inputs();
   for (const struct rounding &r : roundings) {
      for (size_t i = 0; i < inputs.size(); ++i) {
         const uint32_t x = inputs[i], y = inputs[(i * 7 + 5) % inputs.size()];
         float8_shader s;
         nir_def *lo = nir_build_alu1(&s.b, r.op, s.input(x));
         nir_def *hi = nir_build_alu1(&s.b, r.op, s.input(y));
         s.output(nir_vec2(&s.b, lo, hi));
         EXPECT_EQ(s.lower(), "");
         EXPECT_EQ(s.count("pack_e"), 1u);
         EXPECT_EQ(s.count(r.pack), 1u);
         EXPECT_EQ(s.count("bcsel"), r.clamps_infinity ? 2u : 0u);
         const std::vector<uint32_t> got = s.fold();
         ASSERT_EQ(got.size(), 2u);
         expect_byte(r, x, got[0]);
         expect_byte(r, y, got[1]);
      }
   }
   glsl_type_singleton_decref();
}

/* The pack takes fp16 as it is, so nothing may come between the widening and
 * the pack: infinity is clamped in front. */
TEST(AGXFloat8, AGX3CRoundsHalves)
{
   glsl_type_singleton_init_or_ref();
   std::vector<uint16_t> inputs = {0x0001, 0x03ff, 0x0400, 0x7bff, 0x7c00,
                                   0x7c01, 0x7e00, 0x7fff};
   for (uint32_t h = 0; h < 0x7c00; h += 0x35)
      inputs.push_back(h);
   for (const struct rounding &r : roundings) {
      for (size_t i = 0; i < inputs.size(); ++i) {
         const uint16_t x = inputs[i], y = inputs[inputs.size() - 1 - i] | 0x8000;
         float8_shader s;
         nir_def *lo =
            nir_build_alu1(&s.b, r.op, nir_f2f32(&s.b, s.input(x, 16)));
         nir_def *hi =
            nir_build_alu1(&s.b, r.op, nir_f2f32(&s.b, s.input(y, 16)));
         s.output(nir_vec2(&s.b, lo, hi));
         EXPECT_EQ(s.lower(), "");
         EXPECT_EQ(s.count(r.pack), 1u);
         EXPECT_TRUE(s.packs_halves());
         const std::vector<uint32_t> got = s.fold();
         ASSERT_EQ(got.size(), 2u);
         expect_byte(r, fui(_mesa_half_to_float(x)), got[0]);
         expect_byte(r, fui(_mesa_half_to_float(y)), got[1]);
      }
   }
   glsl_type_singleton_decref();
}

/* A vector takes a pack for every two of its bytes, whatever order they are
 * computed in, and two formats never share one. */
TEST(AGXFloat8, AGX3CPairsVectors)
{
   glsl_type_singleton_init_or_ref();
   const uint32_t x[4] = {fui(1.0f), fui(-2.5f), fui(1000.0f), fui(0.01f)};
   const unsigned orders[][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 0, 3, 1}};
   for (const struct rounding &r : roundings) {
      for (const auto &order : orders) {
         for (unsigned n = 1; n <= 4; ++n) {
            float8_shader s;
            nir_def *bytes[4];
            for (unsigned i : order)
               bytes[i] = nir_build_alu1(&s.b, r.op, s.input(x[i]));
            s.output(nir_vec(&s.b, bytes, n));
            EXPECT_EQ(s.lower(), "");
            EXPECT_EQ(s.count("pack_e"), DIV_ROUND_UP(n, 2));
            const std::vector<uint32_t> got = s.fold();
            ASSERT_EQ(got.size(), n);
            for (unsigned i = 0; i < n; ++i)
               expect_byte(r, x[i], got[i]);
         }
      }
   }

   float8_shader s;
   nir_def *lo = nir_f2e4m3fn_sat(&s.b, s.input(x[2]));
   nir_def *hi = nir_f2e5m2_sat(&s.b, s.input(x[2]));
   s.output(nir_vec2(&s.b, lo, hi));
   EXPECT_EQ(s.lower(), "");
   EXPECT_EQ(s.count("pack_e4m3fn_satfn"), 1u);
   EXPECT_EQ(s.count("pack_e5m2_satfn"), 1u);
   const std::vector<uint32_t> got = s.fold();
   ASSERT_EQ(got.size(), 2u);
   EXPECT_EQ(got[0], _mesa_float_to_e4m3fn_sat(1000.0f));
   EXPECT_EQ(got[1], _mesa_float_to_e5m2_sat(1000.0f));
   glsl_type_singleton_decref();
}

/* Two bytes stored to an even address become one 16-bit store of
 * lo | (hi << 8). The pack already gives that value. */
TEST(AGXFloat8, AGX3CPairsReplaceByteMerge)
{
   glsl_type_singleton_init_or_ref();
   for (bool swapped : {false, true}) {
      float8_shader s;
      nir_def *lo = nir_f2e4m3fn_sat(&s.b, s.input(fui(3.0f)));
      nir_def *hi = nir_f2e4m3fn_sat(&s.b, s.input(fui(-0.75f)));
      nir_def *x = nir_u2u16(&s.b, lo);
      nir_def *y = nir_ishl_imm(&s.b, nir_u2u16(&s.b, hi), 8);
      s.output(swapped ? nir_ior(&s.b, y, x) : nir_ior(&s.b, x, y));
      EXPECT_EQ(s.lower(), "");
      EXPECT_EQ(s.count("pack_e4m3fn_satfn"), 1u);
      EXPECT_EQ(s.count("ior"), 0u);
      EXPECT_EQ(s.count("ishl"), 0u);
      const std::vector<uint32_t> got = s.fold();
      ASSERT_EQ(got.size(), 1u);
      EXPECT_EQ(got[0], _mesa_float_to_e4m3fn_sat(3.0f) |
                           (_mesa_float_to_e4m3fn_sat(-0.75f) << 8));
   }
   glsl_type_singleton_decref();
}

/* Ways to put four bytes together to a word */
enum word_form {
   WORD_VECTOR,   /* a vector of bytes */
   WORD_WIDENED,  /* the same after a detour through 16 bits */
   WORD_SPLIT,    /* four scalars */
   WORD_LEANING,  /* one after the other with shifts and ors */
   WORD_BALANCED, /* in halves */
   WORD_FORMS,
};

static nir_def *
word_of_bytes(nir_builder *b, unsigned form, nir_def *const c[4])
{
   nir_def *v[4];

   switch (form) {
   case WORD_VECTOR:
      return nir_pack_32_4x8(b, nir_vec4(b, c[0], c[1], c[2], c[3]));
   case WORD_WIDENED: {
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_u2u16(b, c[i]);
      nir_def *wide = nir_vec(b, v, 4);
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_u2u8(b, nir_channel(b, wide, i));
      return nir_pack_32_4x8(b, nir_vec(b, v, 4));
   }
   case WORD_SPLIT:
      return nir_pack_32_4x8_split(b, c[0], c[1], c[2], c[3]);
   default:
      break;
   }

   for (unsigned i = 0; i < 4; ++i)
      v[i] = nir_u2u32(b, c[i]);

   if (form == WORD_LEANING) {
      nir_def *word = v[0];
      for (unsigned i = 1; i < 4; ++i)
         word = nir_ior(b, word, nir_ishl_imm(b, v[i], 8 * i));
      return word;
   }

   assert(form == WORD_BALANCED);
   nir_def *lo = nir_ior(b, v[0], nir_ishl_imm(b, v[1], 8));
   nir_def *hi = nir_ior(b, v[2], nir_ishl_imm(b, v[3], 8));
   return nir_ior(b, lo, nir_ishl_imm(b, hi, 16));
}

/* Four conversions that end up in one word are the two pairs it is made of. */
TEST(AGXFloat8, AGX3CPairsWords)
{
   glsl_type_singleton_init_or_ref();
   const uint32_t x[4] = {fui(1.0f), fui(-2.5f), fui(1000.0f), fui(0.01f)};
   const unsigned orders[][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 0, 3, 1}};
   for (const struct rounding &r : roundings) {
      for (const auto &order : orders) {
         for (unsigned form = 0; form < WORD_FORMS; ++form) {
            SCOPED_TRACE(testing::Message()
                         << nir_op_infos[r.op].name << " form " << form);
            float8_shader s;
            nir_def *bytes[4];
            for (unsigned i : order)
               bytes[i] = nir_build_alu1(&s.b, r.op, s.input(x[i]));
            s.output(word_of_bytes(&s.b, form, bytes));

            EXPECT_EQ(s.lower(), "");
            EXPECT_EQ(s.count("pack_e"), 2u);
            EXPECT_EQ(s.count(r.pack), 2u);
            EXPECT_EQ(s.count("ior"), 0u);
            EXPECT_EQ(s.count("ishl"), 0u);
            EXPECT_EQ(s.count("pack_32_4x8"), 0u);

            const std::vector<uint32_t> got = s.fold();
            ASSERT_EQ(got.size(), 1u);
            for (unsigned i = 0; i < 4; ++i)
               expect_byte(r, x[i], got[0] >> (8 * i));
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Other bytes of a word keep their places, next to a pair or between two
 * conversions that are not next to each other. */
TEST(AGXFloat8, AGX3CKeepsOtherBytes)
{
   glsl_type_singleton_init_or_ref();
   const uint32_t x[4] = {fui(1.0f), fui(-2.5f), fui(1000.0f), fui(0.01f)};
   const uint8_t plain[4] = {0xa5, 0x3c, 0x00, 0xff};
   for (const struct rounding &r : roundings) {
      for (unsigned converted = 0; converted < 16; ++converted) {
         for (unsigned form = 0; form < WORD_FORMS; ++form) {
            SCOPED_TRACE(testing::Message()
                         << nir_op_infos[r.op].name << " form " << form
                         << " converted " << converted);
            float8_shader s;
            nir_def *bytes[4];
            for (unsigned i = 0; i < 4; ++i) {
               bytes[i] = converted & (1 << i)
                             ? nir_build_alu1(&s.b, r.op, s.input(x[i]))
                             : s.input(plain[i], 8);
            }
            s.output(word_of_bytes(&s.b, form, bytes));

            if (converted) {
               EXPECT_EQ(s.lower(), "");
               EXPECT_EQ(s.count("pack_e"), util_bitcount(converted) -
                                               ((converted & 3) == 3) -
                                               ((converted & 12) == 12));
            } else {
               EXPECT_FALSE(agx_nir_lower_float8_agx3c(s.b.shader));
            }

            const std::vector<uint32_t> got = s.fold();
            ASSERT_EQ(got.size(), 1u);
            for (unsigned i = 0; i < 4; ++i) {
               if (converted & (1 << i))
                  expect_byte(r, x[i], got[0] >> (8 * i));
               else
                  EXPECT_EQ((got[0] >> (8 * i)) & 0xff, plain[i]);
            }
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Bytes that only get widened are loaded as words where their address is that
 * of a word, and each of them keeps its place. */
TEST(AGXFloat8, AGX3CLoadsWords)
{
   glsl_type_singleton_init_or_ref();
   enum { GLOBAL, SHARED, SHARED_ELEMENTS, USED_ELSEWHERE, FORMS };
   /* No NaN in either format */
   const uint8_t memory[8] = {0x01, 0x7b, 0x80, 0x3c, 0xb5, 0x00, 0x42, 0x17};
   const struct {
      unsigned mul, offset, align;
   } places[] = {{1, 0, 1},  {2, 0, 2},  {4, 0, 4},  {4, 1, 1},
                 {16, 2, 2}, {16, 4, 4}, {16, 6, 2}, {16, 0, 16}};
   for (bool e5m2 : {false, true}) {
      for (const auto &place : places) {
         for (unsigned n : {1u, 2u, 3u, 4u, 8u}) {
            for (unsigned form = 0; form < FORMS; ++form) {
               SCOPED_TRACE(testing::Message()
                            << "e5m2 " << e5m2 << " align " << place.mul << "+"
                            << place.offset << " bytes " << n << " form "
                            << form);
               float8_shader s;
               s.b.shader->info.shared_element_index_agx =
                  form == SHARED_ELEMENTS;
               nir_def *bytes;
               if (form == SHARED || form == SHARED_ELEMENTS) {
                  bytes = nir_load_shared(&s.b, n, 8, s.input(64),
                                          .align_mul = place.mul,
                                          .align_offset = place.offset);
               } else {
                  bytes = nir_load_global(&s.b, n, 8, s.input(64, 64),
                                          .align_mul = place.mul,
                                          .align_offset = place.offset);
               }
               for (unsigned i = 0; i < n; ++i) {
                  s.output(nir_build_alu1(
                     &s.b, e5m2 ? nir_op_e5m22f : nir_op_e4m3fn2f,
                     nir_channel(&s.b, bytes, i)));
               }
               if (form == USED_ELSEWHERE)
                  s.output(nir_channel(&s.b, bytes, 0));
               nir_opt_copy_prop(s.b.shader);

               EXPECT_EQ(s.lower(), "");
               nir_intrinsic_instr *load = s.load();
               ASSERT_NE(load, nullptr);
               const unsigned word =
                  form > SHARED ? 1 : MIN3(4u, place.align, n & -n);
               EXPECT_EQ(load->def.bit_size, 8 * word);
               EXPECT_EQ(load->def.num_components, n / word);
               EXPECT_EQ(load->num_components, n / word);
               EXPECT_EQ(nir_intrinsic_align(load), place.align);

               nir_const_value words[8] = {};
               for (unsigned i = 0; i < n; ++i)
                  words[i / word].u64 |= uint64_t(memory[i])
                                         << (8 * (i % word));
               s.b.cursor = nir_after_instr(&load->instr);
               nir_def_rewrite_uses(
                  &load->def, nir_build_imm(&s.b, n / word, 8 * word, words));
               const std::vector<uint32_t> got = s.fold();
               ASSERT_EQ(got.size(), n + (form == USED_ELSEWHERE));
               for (unsigned i = 0; i < n; ++i)
                  EXPECT_EQ(got[i], widen_reference(e5m2, memory[i]));
               if (form == USED_ELSEWHERE) {
                  EXPECT_EQ(got[n], memory[0]);
               }
            }
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Values that only pass through FP8 to be rounded share a pack and an unpack,
 * unless the second one is not there yet when the first one is read. */
TEST(AGXFloat8, AGX3CPairsRoundTrips)
{
   glsl_type_singleton_init_or_ref();
   enum { ROUND_FIRST, READ_BETWEEN, LATE_INPUT, DEPENDENT, FORMS };
   const std::vector<uint32_t> inputs = rounding_inputs();
   for (const struct rounding &r : roundings) {
      const nir_op widen = r.e5m2 ? nir_op_e5m22f : nir_op_e4m3fn2f;
      for (unsigned form = 0; form < FORMS; ++form) {
         const bool dependent = form == DEPENDENT;
         const bool pairs = form == ROUND_FIRST || form == READ_BETWEEN;
         for (size_t i = 0; i < inputs.size(); i += pairs ? 11 : 97) {
            const uint32_t x = inputs[i];
            uint32_t y = inputs[(i * 5 + 3) % inputs.size()];
            float8_shader s;
            nir_def *in_x = s.input(x);
            nir_def *in_y = pairs ? s.input(y) : NULL;
            nir_def *p = nir_build_alu1(&s.b, r.op, in_x);
            nir_def *q =
               form == ROUND_FIRST ? nir_build_alu1(&s.b, r.op, in_y) : NULL;
            nir_def *a = nir_build_alu1(&s.b, widen, p);
            if (form == LATE_INPUT)
               in_y = s.input(y);
            else if (dependent)
               in_y = nir_fmul_imm(&s.b, a, -0.5);
            if (!q)
               q = nir_build_alu1(&s.b, r.op, in_y);
            nir_def *c = nir_build_alu1(&s.b, widen, q);
            s.output(nir_vec2(&s.b, a, c));

            SCOPED_TRACE(testing::Message()
                         << nir_op_infos[r.op].name << " form " << form);
            EXPECT_EQ(s.lower(), "");
            EXPECT_EQ(s.count("pack_e"), pairs ? 1u : 2u);
            EXPECT_EQ(s.count("unpack_e"), 2u);
            EXPECT_EQ(s.count_unpacked(), pairs ? 1u : 2u);

            const std::vector<uint32_t> got = s.fold();
            ASSERT_EQ(got.size(), 2u);
            const uint32_t want_a =
               widen_reference(r.e5m2, round_reference(r, x));
            if (is_f32_nan(want_a)) {
               EXPECT_TRUE(is_f32_nan(got[0])) << std::hex << x;
               /* The sign and payload of a NaN are free. */
               if (dependent)
                  continue;
            } else {
               EXPECT_EQ(got[0], want_a) << std::hex << x;
               if (dependent)
                  y = fui(uif(want_a) * -0.5f);
            }
            const uint32_t want_c =
               widen_reference(r.e5m2, round_reference(r, y));
            if (is_f32_nan(want_c))
               EXPECT_TRUE(is_f32_nan(got[1])) << std::hex << y;
            else
               EXPECT_EQ(got[1], want_c) << std::hex << y;
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Four bytes loaded and stored by a whole shader: the instructions in the
 * binary, and none at all on the chips without them. */
TEST(AGXFloat8, AGX3CInstructionCounts)
{
   const struct {
      enum agx_chip chip;
      bool native;
   } targets[] = {
      {AGX_CHIP_G17C, true},
      {AGX_CHIP_G17P, false},
      {AGX_CHIP_G18G, false},
      {AGX_CHIP_G16G, false},
   };
   /* Two conversions, a load, a store and their addresses, and two more
    * instructions for each infinity to clamp */
   const struct {
      nir_op op;
      bool narrow;
      unsigned format, saturate, instrs;
   } conversions[] = {
      {nir_op_e4m3fn2f, false, 1, 0, 16},
      {nir_op_e5m22f, false, 2, 0, 16},
      {nir_op_f2e4m3fn, true, 1, 0, 16},
      {nir_op_f2e4m3fn_satfn, true, 1, 1, 16},
      {nir_op_f2e4m3fn_sat, true, 1, 1, 24},
      {nir_op_f2e5m2, true, 2, 0, 16},
      {nir_op_f2e5m2_sat, true, 2, 1, 24},
   };
   for (const auto &t : targets) {
      for (const auto &conv : conversions) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "float8_counts");
         nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
         nir_def *data[4];
         if (conv.narrow) {
            nir_def *f = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
            for (unsigned i = 0; i < 4; ++i)
               data[i] = nir_build_alu1(&b, conv.op, nir_channel(&b, f, i));
            nir_store_global(&b, nir_vec(&b, data, 4),
                             nir_iadd_imm(&b, addr, 16), .align_mul = 4);
         } else {
            nir_def *bytes = nir_load_global(&b, 4, 8, addr, .align_mul = 4);
            for (unsigned i = 0; i < 4; ++i)
               data[i] =
                  nir_build_alu1(&b, conv.op, nir_channel(&b, bytes, i));
            nir_store_global(&b, nir_vec(&b, data, 4),
                             nir_iadd_imm(&b, addr, 16), .align_mul = 16);
         }
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.no_preamble = true;
         key.reserved_preamble = 16;
         agx_preprocess_nir(b.shader);
         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));

         SCOPED_TRACE(testing::Message() << "chip " << t.chip << " "
                                         << nir_op_infos[conv.op].name);
         if (t.native) {
            const uint8_t *code = static_cast<const uint8_t *>(part.binary);
            const enum agx3_mnemonic mn =
               conv.narrow ? AGX3_MN_packhfp8 : AGX3_MN_unpackhfp8;
            const unsigned len = conv.narrow ? 12 : 10;
            unsigned found = 0;
            for (size_t i = 0; i + len <= part.info.binary_size; i += 2) {
               uint64_t fields[AGX3_MAX_FIELDS] = {};
               if (agx3_decode(&agx3c_table, code + i, len, mn, fields) >=
                   0) {
                  EXPECT_EQ(fields[conv.narrow ? 59 : 40], conv.format);
                  EXPECT_EQ(fields[58], conv.saturate);
                  ++found;
                  i += len - 2;
               }
            }
            EXPECT_EQ(found, 2u);
            EXPECT_LE(part.info.stats.instrs, conv.instrs);
         } else {
            EXPECT_GT(part.info.stats.instrs, 24u);
         }
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(AGXFloat8, CmatLoweringValidates)
{
   glsl_type_singleton_init_or_ref();
   const struct {
      unsigned size;
      enum glsl_base_type a, b, c;
   } cases[] = {
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2},
      {8, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {8, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN},
   };

   /* AGX3C multiplies FP8 as bfloat16, which its instruction widens to, and
    * every other generation as fp16. */
   for (bool gemm16 : {true, false}) {
      for (const auto &tc : cases) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_fp8_test");
         b.shader->info.cs.has_cooperative_matrix = true;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_variable *va = nir_local_variable_create(
            b.impl, make_cmat(tc.size, tc.a, GLSL_CMAT_USE_A), "a");
         nir_variable *vb = nir_local_variable_create(
            b.impl, make_cmat(tc.size, tc.b, GLSL_CMAT_USE_B), "b");
         nir_variable *vc = nir_local_variable_create(
            b.impl, make_cmat(tc.size, tc.c, GLSL_CMAT_USE_ACCUMULATOR), "c");
         nir_variable *vd = nir_local_variable_create(
            b.impl, make_cmat(tc.size, tc.c, GLSL_CMAT_USE_ACCUMULATOR), "d");
         nir_deref_instr *da = nir_build_deref_var(&b, va);
         nir_deref_instr *db = nir_build_deref_var(&b, vb);
         nir_deref_instr *dc = nir_build_deref_var(&b, vc);
         nir_deref_instr *dd = nir_build_deref_var(&b, vd);

         nir_cmat_construct(&b, &da->def, nir_imm_intN_t(&b, 0x38, 8));
         nir_cmat_construct(&b, &db->def, nir_imm_intN_t(&b, 0x38, 8));
         nir_cmat_construct(&b, &dc->def,
                            tc.c == GLSL_TYPE_FLOAT ? nir_imm_float(&b, 0.0f)
                                                    : nir_imm_intN_t(&b, 0, 8));
         nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
         nir_cmat_convert(&b, &da->def, &dd->def, .saturate = true);

         ASSERT_TRUE(agx_nir_lower_cmat(b.shader, false, false, gemm16, false));
         nir_validate_shader(b.shader, "after agx_nir_lower_cmat fp8");
         /* Match agx_compile_shader_nir_internal: scalarize vector ALU before
          * agx_nir_lower_float8 (leaving vecN wrappers around e4m3fn2f/e5m22f).
          */
         nir_lower_alu_to_scalar(b.shader, NULL, NULL);
         if (gemm16) {
            ASSERT_TRUE(agx_nir_lower_float8_agx3c(b.shader));
            nir_validate_shader(b.shader,
                                "after agx_nir_lower_float8_agx3c cmat");
            EXPECT_FALSE(agx_nir_lower_float8(b.shader));
         } else {
            ASSERT_TRUE(agx_nir_lower_float8(b.shader));
         }
         nir_validate_shader(b.shader, "after agx_nir_lower_float8 fp8 cmat");
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               EXPECT_NE(op, nir_op_f2f16);
               EXPECT_NE(op, nir_op_f2f16_rtne);
               EXPECT_NE(op, nir_op_f2f16_rtz);
               EXPECT_NE(op, nir_op_f2bf);
               if (tc.c == GLSL_TYPE_FLOAT) {
                  EXPECT_NE(op, nir_op_u2f32);
               }
            }
         }
         ralloc_free(b.shader);
      }
   }
   glsl_type_singleton_decref();
}

namespace {

static uint8_t
eval_lowered_f16_to_fp8_shader(nir_shader *shader, uint16_t input)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   std::vector<nir_const_value> vals(impl->ssa_alloc);
   uint8_t result = 0;
   bool stored = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            vals[lc->def.index] = lc->value[0];
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               vals[intr->def.index] = nir_const_value_for_uint(input, 16);
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               result = vals[intr->src[1].ssa->index].u8;
               stored = true;
            }
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info *info = &nir_op_infos[alu->op];
            nir_const_value src[NIR_ALU_MAX_INPUTS];
            nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
            unsigned bit_size =
               nir_alu_type_get_type_size(info->output_type) ? 0
                                                             : alu->def.bit_size;

            for (unsigned i = 0; i < info->num_inputs; ++i) {
               nir_def *def = alu->src[i].src.ssa;
               src[i] = vals[def->index];
               srcs[i] = &src[i];
               if (!bit_size &&
                   !nir_alu_type_get_type_size(info->input_types[i]))
                  bit_size = def->bit_size;
            }

            uint16_t poison = 0;
            /* AGX hardware executes float ops in RTNE + denorm-preserve once
             * agx_nir_lower_fp16_rtz/ftz have lowered shader modes. */
            nir_eval_const_opcode(alu->op, &vals[alu->def.index], &poison, 1,
                                  bit_size ? bit_size : 32, srcs, 0);
            break;
         }
         case nir_instr_type_deref:
            break;
         default:
            ADD_FAILURE() << "unexpected instr type " << instr->type;
            break;
         }
      }
   }
   EXPECT_TRUE(stored);
   return result;
}

static uint8_t
ref_f16_to_fp8(nir_op op, uint16_t h, bool ftz16)
{
   if (ftz16 && (h & 0x7c00u) == 0)
      h &= 0x8000u;
   float f = _mesa_half_to_float(h);
   switch (op) {
   case nir_op_f2e5m2:
      return _mesa_float_to_e5m2(f);
   case nir_op_f2e5m2_sat:
      return _mesa_float_to_e5m2_sat(f);
   case nir_op_f2e4m3fn:
      return _mesa_float_to_e4m3fn(f);
   case nir_op_f2e4m3fn_sat:
      return _mesa_float_to_e4m3fn_sat(f);
   case nir_op_f2e4m3fn_satfn:
      return std::isinf(f) ? (uint8_t)(0x7fu | ((h >> 8) & 0x80u))
                           : _mesa_float_to_e4m3fn_sat(f);
   default:
      UNREACHABLE("unexpected fp8 op");
   }
}

} /* namespace */

/* Every one of the 65,536 FP16 bit patterns converts bit-exactly through the
 * direct 16-bit FP16->FP8 fast path across FTZ(16) and RTZ(16) modes. */
TEST(AGXFloat8, Float16ToFP8All65536)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {
      nir_op_f2e5m2,
      nir_op_f2e5m2_sat,
      nir_op_f2e4m3fn,
      nir_op_f2e4m3fn_sat,
      nir_op_f2e4m3fn_satfn,
   };

   for (nir_op op : ops) {
      const bool is_e5m2 = (op == nir_op_f2e5m2 || op == nir_op_f2e5m2_sat);
      for (bool ftz16 : {false, true}) {
         for (bool rtz16 : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "f16_to_fp8_all65536");
            unsigned mode = 0;
            if (ftz16)
               mode |= FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
            if (rtz16)
               mode |= FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
            b.shader->info.float_controls_execution_mode = mode;

            nir_def *h = nir_load_preamble(&b, 1, 16, .base = 0);
            nir_def *f32 = nir_f2f32(&b, h);
            nir_def *res = nir_build_alu1(&b, op, f32);
            nir_variable *out = nir_variable_create(
               b.shader, nir_var_shader_out, glsl_uint8_t_type(), "out");
            nir_store_var(&b, out, res, 1);

            ASSERT_TRUE(agx_nir_lower_float8(b.shader));
            nir_validate_shader(b.shader, "after agx_nir_lower_float8 f16->fp8");

            const bool expect_fused = is_e5m2 || !rtz16;
            bool has_f2f32 = false;
            bool has_32bit_alu = false;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_f2f32)
                     has_f2f32 = true;
                  if (alu->def.bit_size == 32)
                     has_32bit_alu = true;
               }
            }
            EXPECT_EQ(has_f2f32, !expect_fused)
               << nir_op_infos[op].name << " ftz16=" << ftz16
               << " rtz16=" << rtz16;
            EXPECT_EQ(has_32bit_alu, !expect_fused)
               << nir_op_infos[op].name << " ftz16=" << ftz16
               << " rtz16=" << rtz16;

            if (rtz16)
               agx_nir_lower_fp16_rtz(b.shader);
            if (ftz16)
               agx_nir_lower_fp16_ftz(b.shader);
            nir_validate_shader(b.shader, "after fp16 rtz/ftz");
            nir_index_ssa_defs(b.impl);

            for (unsigned h_bits = 0; h_bits < 65536; ++h_bits) {
               uint8_t got =
                  eval_lowered_f16_to_fp8_shader(b.shader, (uint16_t)h_bits);
               uint8_t exp = ref_f16_to_fp8(op, (uint16_t)h_bits, ftz16);
               if (is_e5m2 ? is_e5m2_nan(exp) : is_e4m3_nan(exp)) {
                  ASSERT_TRUE(is_e5m2 ? is_e5m2_nan(got) : is_e4m3_nan(got))
                     << nir_op_infos[op].name << " ftz16=" << ftz16
                     << " rtz16=" << rtz16 << " h=0x" << std::hex << h_bits;
               } else {
                  ASSERT_EQ(got, exp)
                     << nir_op_infos[op].name << " ftz16=" << ftz16
                     << " rtz16=" << rtz16 << " h=0x" << std::hex << h_bits;
               }
            }

            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}

/* f2f32(f64) must not match the 16-bit FP16->FP8 fast path, and vector
 * FP16->FP8 conversions fuse cleanly across all lanes. */
TEST(AGXFloat8, Float16ToFP8GuardsAndVector)
{
   glsl_type_singleton_init_or_ref();

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_fp8_guard");
      nir_def *d = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *res = nir_f2e5m2(&b, nir_f2f32(&b, d));
      nir_variable *out = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_uint8_t_type(), "out");
      nir_store_var(&b, out, res, 1);

      ASSERT_TRUE(agx_nir_lower_float8(b.shader));
      nir_validate_shader(b.shader, "after f64->fp8 guard");
      bool has_f2f32 = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_f2f32)
               has_f2f32 = true;
         }
      }
      EXPECT_TRUE(has_f2f32);
      ralloc_free(b.shader);
   }

   for (nir_op op : {nir_op_f2e4m3fn_sat, nir_op_f2e5m2_sat}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f16vec4_to_fp8");
      nir_def *h = nir_load_preamble(&b, 4, 16, .base = 0);
      nir_def *res = nir_build_alu1(&b, op, nir_f2f32(&b, h));
      nir_variable *out = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_vector_type(GLSL_TYPE_UINT8, 4), "out");
      nir_store_var(&b, out, res, 0xf);

      ASSERT_TRUE(agx_nir_lower_float8(b.shader));
      nir_validate_shader(b.shader, "after f16vec4->fp8");
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            EXPECT_NE(alu->op, nir_op_f2f32);
            EXPECT_NE(alu->def.bit_size, 32u);
         }
      }
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}
