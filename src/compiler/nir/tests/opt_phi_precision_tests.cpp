/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"

class nir_opt_phi_precision_test : public nir_test {
protected:
   nir_opt_phi_precision_test()
      : nir_test::nir_test("nir_opt_phi_precision_test", MESA_SHADER_COMPUTE)
   {
      index = nir_load_local_invocation_index(b);
      value = nir_u2f32(b, index);
      addr = nir_undef(b, 1, 64);
   }

   /* Adds up a 32-bit float in a loop. The sum is live around the loop, scaled
    * is not used at all.
    */
   void build_sum()
   {
      nir_def *zero = nir_imm_float(b, 0.0);
      nir_block *preheader = nir_cursor_current_block(b->cursor);
      loop = nir_push_loop(b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *phi = nir_phi_instr_create(b->shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, preheader, zero);

      sum = nir_fadd(b, &phi->def, value);
      scaled = nir_fmul(b, &phi->def, value);

      nir_if *nif = nir_push_if(b, nir_fge_imm(b, sum, 100.0));
      brk = nir_cursor_current_block(b->cursor);
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, nif);

      nir_phi_instr_add_src(phi, nir_cursor_current_block(b->cursor), sum);
      nir_pop_loop(b, loop);
      nir_instr_insert(nir_before_block(header), &phi->instr);
   }

   nir_def *build_exit_phi(nir_def *def)
   {
      nir_phi_instr *phi = nir_phi_instr_create(b->shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, brk, def);
      nir_builder_instr_insert(b, &phi->instr);
      return &phi->def;
   }

   bool run()
   {
      nir_validate_shader(b->shader, NULL);
      bool progress = nir_opt_phi_precision(b->shader);
      nir_validate_shader(b->shader, NULL);
      return progress;
   }

   unsigned conversions_in_loop()
   {
      unsigned count = 0;
      nir_foreach_block_in_cf_node(block, &loop->cf_node) {
         nir_foreach_instr(instr, block) {
            count += instr->type == nir_instr_type_alu &&
                     nir_instr_as_alu(instr)->op == nir_op_f2f16;
         }
      }
      return count;
   }

   nir_def *index, *value, *addr;
   nir_def *sum, *scaled;
   nir_loop *loop;
   nir_block *brk;
};

TEST_F(nir_opt_phi_precision_test, loop_result_is_narrowed_behind_loop)
{
   nir_if *nif = nir_push_if(b, nir_ine_imm(b, index, 0));
   build_sum();
   nir_push_else(b, nif);
   nir_def *zero = nir_imm_float(b, 0.0);
   nir_pop_if(b, nif);
   nir_store_global(b, nir_f2f16(b, nir_if_phi(b, sum, zero)), addr);

   EXPECT_TRUE(run());
   EXPECT_EQ(conversions_in_loop(), 0u);
}

TEST_F(nir_opt_phi_precision_test, exit_phi_stays_wide)
{
   build_sum();
   nir_store_global(b, nir_f2f16(b, build_exit_phi(sum)), addr);

   EXPECT_FALSE(run());
}

TEST_F(nir_opt_phi_precision_test, exit_phi_with_only_use_is_narrowed)
{
   build_sum();
   nir_store_global(b, nir_f2f16(b, build_exit_phi(scaled)), addr);

   EXPECT_TRUE(run());
   EXPECT_EQ(conversions_in_loop(), 1u);
}
