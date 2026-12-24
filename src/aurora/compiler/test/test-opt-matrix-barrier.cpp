/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <string>
#include <gtest/gtest.h>
#include "agx3_matrix_core.h"
#include "agx3_pack.h"
#include "agx_test.h"

/*
 * A step of a matrix multiply loop loads its operands from shared memory
 * between two barriers. The second barrier only has to follow the loads, so it
 * and the loads should lead the multiplies.
 *
 * The tests spell the order of a block, one letter per instruction: B is a
 * barrier, l a shared load, s a shared store, d a buffer load, m a multiply.
 */

class MatrixBarrier : public testing::Test {
 protected:
   MatrixBarrier()
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      ctx = b->shader;

      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = 128;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
   }

   ~MatrixBarrier()
   {
      ralloc_free(mem);
   }

   void barrier()
   {
      agx_scoped_barrier_agx3(b, AGX3_BARRIER_SCOPE_THREADGROUP);
   }

   agx_index load(agx_index address)
   {
      agx_index channels[8];
      for (unsigned v = 0; v < 2; ++v) {
         agx_index vec = agx_vec_temp(ctx, AGX_SIZE_16, 4);
         agx_local_load_to(b, vec, agx_immediate(8 * v), address,
                           AGX_FORMAT_I16, 0xf);
         agx_instr *split = agx_split(b, 4, vec);
         for (unsigned i = 0; i < 4; ++i) {
            split->dest[i] = channels[4 * v + i] = agx_temp(ctx, AGX_SIZE_16);
         }
      }

      agx_index operand = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *collect = agx_collect_to(b, operand, 8);
      for (unsigned i = 0; i < 8; ++i)
         collect->src[i] = channels[i];
      return operand;
   }

   void store()
   {
      agx_index value = agx_temp(ctx, AGX_SIZE_32);
      agx_mov_imm_to(b, value, 0);
      agx_local_store(b, value, agx_immediate(64), agx_immediate(0),
                      AGX_FORMAT_I32, 0x1);
   }

   void multiply(agx_index x, agx_index y)
   {
      agx_index sum = agx_vec_temp(ctx, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(
         b, sum, x, y, acc,
         AGX3_MATRIX_INPUT_F16 | (AGX3_MATRIX_INPUT_F16 << 4) |
            (acc.type == AGX_INDEX_NULL ? AGX3_MATRIX_ZERO_ACCUM : 0));
      acc = sum;
   }

   /* Loads two operands right before each multiply, "llllm" */
   void multiplies(unsigned count)
   {
      for (unsigned i = 0; i < count; ++i) {
         agx_index x = load(agx_immediate(0));
         multiply(x, load(agx_immediate(0)));
      }
   }

   std::string order()
   {
      std::string s;
      agx_foreach_instr_in_block(agx_start_block(ctx), I) {
         switch (I->op) {
         case AGX_OPCODE_SCOPED_BARRIER_AGX3:
            s += 'B';
            break;
         case AGX_OPCODE_LOCAL_LOAD:
            s += 'l';
            break;
         case AGX_OPCODE_LOCAL_STORE:
            s += 's';
            break;
         case AGX_OPCODE_DEVICE_LOAD:
            s += 'd';
            break;
         case AGX_OPCODE_MATMAD16_AGX3:
            s += 'm';
            break;
         default:
            break;
         }
      }
      return s;
   }

   bool run()
   {
      agx_instr *split = agx_split(b, 8, acc);
      for (unsigned i = 0; i < 8; ++i)
         split->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, split->dest[0]);

      agx_validate(ctx, "test");
      const bool progress = agx_opt_matrix_barrier(ctx);
      agx_validate(ctx, "agx_opt_matrix_barrier");
      return progress;
   }

   /* Whether a barrier gets past `count` multiplies */
   bool passes(unsigned count)
   {
      barrier();
      multiplies(count);
      barrier();
      const std::string before = order();
      const bool progress = run();
      EXPECT_EQ(progress, order() != before);
      return progress;
   }

   void *mem;
   agx_builder *b;
   agx_context *ctx;
   agx_shader_key key = {};
   agx_index acc = agx_null();
};

TEST_F(MatrixBarrier, LoadsAndBarrierLeadTheMultiplies)
{
   barrier();
   multiplies(3);
   barrier();
   ASSERT_EQ(order(), "BllllmllllmllllmB");

   EXPECT_TRUE(run());
   EXPECT_EQ(order(), "BllllllllllllBmmm");
   EXPECT_FALSE(agx_opt_matrix_barrier(ctx));
}

TEST_F(MatrixBarrier, LaterBarriersPassTheSameMultiplies)
{
   barrier();
   multiplies(1);
   barrier();
   multiplies(1);
   barrier();
   ASSERT_EQ(order(), "BllllmBllllmB");

   EXPECT_TRUE(run());
   EXPECT_EQ(order(), "BllllBllllBmm");
}

TEST_F(MatrixBarrier, LaterBarriersPassMultipliesThatWerePassed)
{
   barrier();
   multiplies(1);
   barrier();
   agx_index x = load(agx_immediate(0));
   agx_index y = load(agx_immediate(0));
   barrier();
   multiply(x, y);
   ASSERT_EQ(order(), "BllllmBllllBm");

   EXPECT_TRUE(run());
   EXPECT_EQ(order(), "BllllBllllBmm");
}

TEST_F(MatrixBarrier, OtherAccessesKeepTheirPlace)
{
   barrier();
   multiplies(2);
   agx_device_load_to(b, agx_vec_temp(ctx, AGX_SIZE_32, 4),
                      agx_uniform(0, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      0xf, 0, false);
   multiplies(1);
   store();
   multiplies(2);
   barrier();
   ASSERT_EQ(order(), "BllllmllllmdllllmsllllmllllmB");

   EXPECT_TRUE(run());
   EXPECT_EQ(order(), "BllllmllllmdllllmsllllllllBmm");
}

TEST_F(MatrixBarrier, LoadsFollowTheirAddress)
{
   barrier();
   multiplies(1);
   agx_index address = agx_temp(ctx, AGX_SIZE_16);
   agx_mov_imm_to(b, address, 32);
   agx_index x = load(address);
   multiply(x, x);
   multiplies(1);
   barrier();
   ASSERT_EQ(order(), "BllllmllmllllmB");

   /* The first of the two loads at the address fixes the place of the rest */
   EXPECT_TRUE(run());
   EXPECT_EQ(order(), "BllllmllllllBmm");
}

TEST_F(MatrixBarrier, LoadsReachTheLastAccess)
{
   barrier();
   agx_index address = agx_temp(ctx, AGX_SIZE_16);
   agx_mov_imm_to(b, address, 32);
   store();
   multiplies(1);
   agx_index x = load(address);
   multiply(x, x);
   barrier();
   ASSERT_EQ(order(), "BsllllmllmB");

   EXPECT_TRUE(run());
   EXPECT_EQ(order(), "BsllllllBmm");
}

TEST_F(MatrixBarrier, NothingToPass)
{
   multiplies(1);
   barrier();
   multiplies(1);
   store();
   agx_index x = load(agx_immediate(0));
   agx_index y = load(agx_immediate(0));
   barrier();
   multiply(x, y);

   EXPECT_FALSE(run());
   EXPECT_EQ(order(), "llllmBllllmsllllBm");
}

/* A multiply holds two operands of 8 half registers, and 16 are the sum. 12
 * multiplies need 208 then, the most that 512 threads can have. */
TEST_F(MatrixBarrier, OperandsLeaveThreads)
{
   EXPECT_TRUE(passes(12));
}

TEST_F(MatrixBarrier, OperandsWouldCostThreads)
{
   EXPECT_FALSE(passes(13));
}

TEST_F(MatrixBarrier, OperandsExceedTheRegisterFile)
{
   EXPECT_FALSE(passes(17));
}

TEST_F(MatrixBarrier, OtherChipsAreUnchanged)
{
   barrier();
   multiplies(2);
   barrier();
   const std::string before = order();

   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   EXPECT_FALSE(run());
   EXPECT_EQ(order(), before);

   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.emit_agx3d = true;
   EXPECT_FALSE(agx_opt_matrix_barrier(ctx));
   EXPECT_EQ(order(), before);
}
