/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace {

/* D = A B + C whose K is split into pieces. Every piece stands for a single
 * number here, so running the split instructions on those numbers has to give
 * C plus the sum over k of A(k) B(k), as it does for the real matrices.
 */
class nir_lower_cooperative_matrix_test : public nir_test {
protected:
   nir_lower_cooperative_matrix_test()
      : nir_test::nir_test("nir_lower_cooperative_matrix_test")
   {
      b->shader->info.cs.has_cooperative_matrix = true;
   }

   nir_deref_instr *matrix(const char *name, unsigned rows, unsigned cols,
                           enum glsl_base_type type, enum glsl_cmat_use use)
   {
      struct glsl_cmat_description desc = {};
      desc.rows = rows;
      desc.cols = cols;
      desc.element_type = type;
      desc.scope = SCOPE_SUBGROUP;
      desc.use = use;
      return nir_build_deref_var(
         b, nir_local_variable_create(b->impl, glsl_cmat_type(&desc), name));
   }

   int64_t wrap(int64_t v, bool is_signed)
   {
      return is_signed ? (int64_t)(int32_t)v : (int64_t)(uint32_t)v;
   }

   int64_t clamp(int64_t v, bool is_signed)
   {
      return is_signed ? std::clamp<int64_t>(v, INT32_MIN, INT32_MAX)
                       : std::clamp<int64_t>(v, 0, UINT32_MAX);
   }

   void check(const std::vector<int64_t> &a, const std::vector<int64_t> &bb,
              int64_t c, bool saturate, unsigned signed_mask)
   {
      const bool is_signed = signed_mask & NIR_CMAT_RESULT_SIGNED;
      const enum glsl_base_type acc =
         is_signed ? GLSL_TYPE_INT : GLSL_TYPE_UINT;
      const unsigned k = 16 * a.size();
      nir_deref_instr *da =
         matrix("a", 16, k, GLSL_TYPE_INT8, GLSL_CMAT_USE_A);
      nir_deref_instr *db =
         matrix("b", k, 16, GLSL_TYPE_INT8, GLSL_CMAT_USE_B);
      nir_deref_instr *dc =
         matrix("c", 16, 16, acc, GLSL_CMAT_USE_ACCUMULATOR);
      nir_deref_instr *dd =
         matrix("d", 16, 16, acc, GLSL_CMAT_USE_ACCUMULATOR);
      nir_def *muladd[] = {&dd->def, &da->def, &db->def, &dc->def};
      nir_intrinsic_instr *intr =
         nir_intrinsic_instr_create(b->shader, nir_intrinsic_cmat_muladd);
      for (unsigned i = 0; i < 4; ++i)
         intr->src[i] = nir_src_for_ssa(muladd[i]);
      nir_intrinsic_set_saturate(intr, saturate);
      nir_intrinsic_set_cmat_signed_mask(intr, (nir_cmat_signed)signed_mask);
      nir_builder_instr_insert(b, &intr->instr);

      const nir_lower_coopmat_args args = {16, 16, 16};
      ASSERT_TRUE(
         nir_lower_cooperative_matrix_flexible_dimensions(b->shader, &args));
      nir_validate_shader(b->shader, "after splitting a product");

      /* The pieces have the name of their matrix, in order of K. */
      std::map<const nir_variable *, int64_t> value;
      std::map<std::string, unsigned> pieces;
      nir_foreach_function_temp_variable(var, b->impl) {
         const struct glsl_cmat_description *desc =
            glsl_get_cmat_description(var->type);
         if (desc->rows != 16 || desc->cols != 16)
            continue;
         const unsigned piece = pieces[var->name]++;
         if (!strcmp(var->name, "a"))
            value[var] = a.at(piece);
         else if (!strcmp(var->name, "b"))
            value[var] = bb.at(piece);
         else if (!strcmp(var->name, "c"))
            value[var] = c;
      }
      ASSERT_EQ(pieces["a"], a.size());
      ASSERT_EQ(pieces["b"], bb.size());

      const nir_variable *result = nir_deref_instr_get_variable(dd);
      const nir_variable *addend = nir_deref_instr_get_variable(dc);
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            intr = nir_instr_as_intrinsic(instr);
            auto src = [&](unsigned i) {
               return value.at(nir_intrinsic_get_var(intr, i));
            };
            int64_t v;
            bool sat;
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_construct:
               v = nir_src_as_int(intr->src[1]);
               sat = false;
               break;
            case nir_intrinsic_cmat_muladd:
               v = src(3) + src(1) * src(2);
               sat = nir_intrinsic_saturate(intr);
               break;
            case nir_intrinsic_cmat_binary_op:
               ASSERT_EQ(nir_intrinsic_alu_op(intr),
                         is_signed ? nir_op_iadd_sat : nir_op_uadd_sat);
               v = src(1) + src(2);
               sat = true;
               break;
            default:
               FAIL() << "unexpected "
                      << nir_intrinsic_infos[intr->intrinsic].name;
            }
            value[nir_intrinsic_get_var(intr, 0)] =
               sat ? clamp(v, is_signed) : wrap(v, is_signed);
         }
      }

      int64_t sum = c;
      for (unsigned i = 0; i < a.size(); ++i)
         sum += a[i] * bb[i];
      EXPECT_EQ(value.at(result),
                saturate ? clamp(sum, is_signed) : wrap(sum, is_signed));
      EXPECT_EQ(value.at(addend), c) << "the product wrote to C";
   }
};

const unsigned all_signed = NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                            NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;

TEST_F(nir_lower_cooperative_matrix_test, muladd_keeps_c)
{
   check({3, -5, 7, 11}, {2, 4, -6, 8}, 1000, false, all_signed);
}

TEST_F(nir_lower_cooperative_matrix_test, muladd_wraps)
{
   check({100, 100}, {100, 100}, INT32_MAX - 10, false, all_signed);
}

/* The sum passes the largest value on the way and comes back. */
TEST_F(nir_lower_cooperative_matrix_test, muladd_saturates_once)
{
   check({100, -100}, {100, 100}, INT32_MAX - 10, true, all_signed);
}

TEST_F(nir_lower_cooperative_matrix_test, muladd_saturates_once_low)
{
   check({-100, 90, 5}, {100, 100, 1}, INT32_MIN + 10, true, all_signed);
}

TEST_F(nir_lower_cooperative_matrix_test, muladd_saturates_unsigned)
{
   check({100, 1}, {100, 1}, UINT32_MAX - 10000, true, 0);
}

TEST_F(nir_lower_cooperative_matrix_test, muladd_saturates_high)
{
   check({100, 1}, {100, 1}, INT32_MAX - 10, true, all_signed);
}

}
