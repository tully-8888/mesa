/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <map>
#include <random>
#include <vector>
#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

/* Loops that multiply matrices, written like the lowering leaves them */
class MatrixAddresses : public testing::Test {
 protected:
   MatrixAddresses()
   {
      glsl_type_singleton_init_or_ref();
      reset();
   }

   ~MatrixAddresses()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   void reset()
   {
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "matrix addresses");
      phis.clear();
      base = nir_load_preamble(&b, 1, 64, .base = 0);
      limit = uniform(4);
   }

   nir_def *uniform(int index)
   {
      return nir_load_preamble(&b, 1, 32, .base = index);
   }

   nir_def *phi(nir_block *before, nir_def *init)
   {
      nir_phi_instr *instr = nir_phi_instr_create(b.shader);
      nir_def_init(&instr->instr, &instr->def, init->num_components,
                   init->bit_size);
      nir_phi_instr_add_src(instr, before, init);
      nir_builder_instr_insert(&b, &instr->instr);

      const unsigned index = phis.size();
      phis[&instr->def] = index;
      return &instr->def;
   }

   static void next(nir_def *phi, nir_block *latch, nir_def *value)
   {
      nir_phi_src *src =
         nir_phi_instr_add_src(nir_def_as_phi(phi), latch, value);

      /* The phi is part of the shader already */
      list_addtail(&src->src.use_link, &value->uses);
   }

   struct loop {
      nir_loop *loop;
      nir_def *counter, *other;
      std::vector<nir_def *> accumulators;
      bool test_first;
   };

   /* Open a loop with a number of accumulators of 16 halves each */
   struct loop begin(unsigned accumulators, bool test_first = false)
   {
      struct loop l = {.test_first = test_first};
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);
      nir_def *zeroes = nir_imm_zero(&b, 8, 32);
      nir_block *before = nir_cursor_current_block(b.cursor);

      l.loop = nir_push_loop(&b);
      l.counter = phi(before, zero);
      l.other = phi(before, one);
      for (unsigned i = 0; i < accumulators; ++i)
         l.accumulators.push_back(phi(before, zeroes));

      if (test_first)
         nir_break_if(&b, nir_uge(&b, l.counter, limit));

      return l;
   }

   nir_def *load(nir_def *offset)
   {
      return nir_load_agx(&b, 1, 32, base, offset,
                          .format = PIPE_FORMAT_R32_UINT);
   }

   void store(nir_def *value, nir_def *offset)
   {
      nir_store_agx(&b, value, base, offset, .format = PIPE_FORMAT_R32_UINT);
   }

   /* The eight words that one K step of a 2x2 block of tiles reads */
   std::vector<nir_def *>
   int8_step_words(const struct loop &l,
                   enum gl_access_qualifier access = ACCESS_NON_WRITEABLE)
   {
      nir_def *ptr = nir_iadd(&b, base, nir_u2u64(&b, l.counter));
      std::vector<nir_def *> words;
      for (unsigned i = 0; i < 8; ++i)
         words.push_back(nir_load_global(&b, 1, 32,
                                         nir_iadd_imm(&b, ptr, 4096 * i),
                                         .access = access, .align_mul = 4));
      return words;
   }

   /* Multiply each pair of loads into an accumulator, and close the loop */
   void end(struct loop &l, const std::vector<nir_def *> &loads,
            bool multiply = true)
   {
      std::vector<nir_def *> results;
      for (unsigned i = 0; i < l.accumulators.size(); ++i) {
         nir_def *a = loads[(2 * i) % loads.size()];
         nir_def *bb = loads[(2 * i + 1) % loads.size()];

         if (multiply) {
            results.push_back(nir_cmat_muladd_agx(
               &b, nir_vec2(&b, a, bb), nir_vec2(&b, bb, a), l.accumulators[i],
               .src_type = nir_type_int8, .src_type2 = nir_type_int8));
         } else {
            results.push_back(
               nir_iadd(&b, l.accumulators[i],
                        nir_replicate(&b, nir_iadd(&b, a, bb), 8)));
         }
      }

      nir_def *counter = nir_iadd_imm(&b, l.counter, 16);
      nir_def *other = nir_ixor(&b, l.other, counter);
      if (!l.test_first)
         nir_break_if(&b, nir_uge(&b, counter, limit));

      nir_block *latch = nir_cursor_current_block(b.cursor);
      next(l.counter, latch, counter);
      next(l.other, latch, other);
      for (unsigned i = 0; i < l.accumulators.size(); ++i)
         next(l.accumulators[i], latch, results[i]);

      nir_pop_loop(&b, l.loop);

      if (!l.test_first)
         l.accumulators = results;
   }

   /* Any 32-bit value will do for what the shader reads. The same instruction
    * reads the same value in every place.
    */
   static uint32_t input(uint32_t seed, uint32_t kind, uint32_t index)
   {
      std::seed_seq seq{seed, kind, index};
      uint32_t value;
      seq.generate(&value, &value + 1);
      return value;
   }

   typedef std::map<std::pair<nir_def *, unsigned>, uint32_t> values;

   uint32_t eval(nir_scalar s, uint32_t seed, values &known)
   {
      s = nir_scalar_chase_movs(s);
      if (nir_scalar_is_const(s))
         return nir_scalar_as_uint(s);

      auto found = known.find({s.def, s.comp});
      if (found != known.end())
         return found->second;

      uint32_t value = 0;
      if (nir_scalar_is_intrinsic(s)) {
         nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
         const unsigned index =
            nir_intrinsic_has_base(intr) ? nir_intrinsic_base(intr) : 0;
         value = input(seed, 1 + intr->intrinsic, index + 256 * s.comp);
      } else if (phis.count(s.def)) {
         value = input(seed, 0, phis[s.def]);
      } else if (nir_scalar_is_alu(s)) {
         uint32_t src[4] = {0};
         const nir_op op = nir_scalar_alu_op(s);
         for (unsigned i = 0; i < nir_op_infos[op].num_inputs; ++i)
            src[i] = eval(nir_scalar_chase_alu_src(s, i), seed, known);

         switch (op) {
         case nir_op_iadd:
            value = src[0] + src[1];
            break;
         case nir_op_isub:
            value = src[0] - src[1];
            break;
         case nir_op_ineg:
            value = -src[0];
            break;
         case nir_op_imul:
            value = src[0] * src[1];
            break;
         case nir_op_ishl:
            value = src[0] << (src[1] & 31);
            break;
         case nir_op_ushr:
            value = src[0] >> (src[1] & 31);
            break;
         case nir_op_iand:
            value = src[0] & src[1];
            break;
         case nir_op_ior:
            value = src[0] | src[1];
            break;
         case nir_op_ixor:
            value = src[0] ^ src[1];
            break;
         case nir_op_imadshl_agx:
            value = src[0] * src[1] + (src[2] << (src[3] & 31));
            break;
         default:
            ADD_FAILURE() << "cannot evaluate " << nir_op_infos[op].name;
         }
      } else {
         ADD_FAILURE() << "cannot evaluate this kind of value";
      }

      known[{s.def, s.comp}] = value;
      return value;
   }

   /* The addresses of all loads and stores, for several inputs */
   std::vector<uint32_t> addresses()
   {
      std::vector<uint32_t> result;

      for (uint32_t seed = 0; seed < 16; ++seed) {
         values known;

         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_agx) {
                  result.push_back(
                     eval(nir_get_scalar(intr->src[1].ssa, 0), seed, known));
               } else if (intr->intrinsic == nir_intrinsic_store_agx) {
                  result.push_back(
                     eval(nir_get_scalar(intr->src[2].ssa, 0), seed, known));
               }
            }
         }
      }

      return result;
   }

   /* Run the pass. The addresses must stay the same in any case. */
   bool optimize(unsigned budget = 256)
   {
      nir_validate_shader(b.shader, "before");
      const std::vector<uint32_t> before = addresses();
      const bool progress = agx_nir_opt_matrix_addresses(
         b.shader, AGX_ISA_ENCODING_AGX3C, budget, false);

      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(before, addresses());
      return progress;
   }

   static bool is_free(nir_instr *instr)
   {
      if (instr->type == nir_instr_type_alu) {
         const nir_op op = nir_instr_as_alu(instr)->op;
         return op == nir_op_mov || nir_op_is_vec(op);
      }

      return instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_preamble;
   }

   /* Instructions in the loop, without its loads and multiplies */
   static unsigned other_instrs(nir_loop *loop)
   {
      unsigned count = 0;

      nir_foreach_block_in_cf_node(block, &loop->cf_node) {
         nir_foreach_instr(instr, block) {
            if (is_free(instr))
               continue;

            if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_op op =
                  nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_load_agx ||
                   op == nir_intrinsic_cmat_muladd_agx)
                  continue;
            }

            ++count;
         }
      }

      return count;
   }

   /* The addresses of a 32x32x16 product of a workgroup of 128 invocations,
    * with the sums in the order that nir_opt_reassociate() leaves them in.
    */
   std::vector<nir_def *> workgroup_loads(nir_def *counter)
   {
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *id = nir_load_subgroup_id(&b);
      nir_def *high = nir_iand_imm(&b, lane, 16);

      nir_def *row =
         nir_ior(&b, nir_iand_imm(&b, lane, 6), nir_ushr_imm(&b, high, 1));
      nir_def *row_b =
         nir_ior(&b, nir_ushr_imm(&b, nir_iand_imm(&b, lane, 6), 1),
                 nir_ushr_imm(&b, high, 2));
      nir_def *col =
         nir_ior(&b,
                 nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                 nir_iand_imm(&b, lane, 1), nir_imm_int(&b, 3)),
                 nir_ushr_imm(&b, nir_iand_imm(&b, lane, 8), 1));
      nir_def *a_group = nir_ishl_imm(&b, nir_ushr_imm(&b, id, 1), 15);
      nir_def *b_group = nir_ishl_imm(&b, nir_iand_imm(&b, id, 1), 15);

      nir_def *a[2], *bb[2];
      for (unsigned i = 0; i < 2; ++i) {
         a[i] = nir_iadd(&b, nir_iadd(&b, start_a[i], a_group), counter);
         a[i] =
            nir_iadd(&b, nir_ishl_imm(&b, row, 11), nir_iadd(&b, a[i], col));

         bb[i] = nir_iadd(&b, counter, nir_iadd(&b, start_b[i], b_group));
         bb[i] = nir_iadd(&b, col, bb[i]);
      }

      nir_def *b_row = nir_ishl_imm(&b, row_b, 11);
      nir_def *b_next = nir_iadd_imm(&b, b_row, 0x4000);

      return {
         load(a[0]),
         load(nir_iadd(&b, b_row, bb[0])),
         load(a[1]),
         load(nir_iadd(&b, b_next, bb[0])),
         load(nir_iadd(&b, b_row, bb[1])),
         load(nir_iadd(&b, b_next, bb[1])),
      };
   }

   void workgroup_starts()
   {
      start_a[0] = nir_ishl_imm(&b, uniform(6), 17);
      start_a[1] = nir_iadd_imm(&b, start_a[0], 0x10000);
      start_b[0] = nir_ishl_imm(&b, uniform(8), 17);
      start_b[1] = nir_iadd_imm(&b, start_b[0], 0x10000);
   }

   void store_all(const struct loop &l, nir_def *offset)
   {
      for (unsigned i = 0; i < l.accumulators.size(); ++i) {
         store(nir_trim_vector(&b, l.accumulators[i], 4),
               nir_iadd_imm(&b, offset, 64 * i));
      }
   }

   nir_builder b = {};
   nir_def *base, *limit;
   nir_def *start_a[2], *start_b[2];
   std::map<nir_def *, unsigned> phis;
};

/* Six addresses take six additions. The counter and the test are left. */
TEST_F(MatrixAddresses, AddsOncePerAddress)
{
   for (bool test_first : {false, true}) {
      reset();
      workgroup_starts();

      struct loop l = begin(4, test_first);
      end(l, workgroup_loads(l.counter));
      store_all(l, nir_iadd(&b, nir_load_subgroup_invocation(&b), start_a[0]));

      EXPECT_GT(other_instrs(l.loop), 30u);
      EXPECT_TRUE(optimize());
      EXPECT_EQ(other_instrs(l.loop), 6u + 2u) << test_first;
   }
}

/* A floating-point product may have been widened from byte loads. */
TEST_F(MatrixAddresses, PreservesWideLoadSchedules)
{
   for (unsigned bits : {8u, 16u}) {
      reset();
      workgroup_starts();
      struct loop l = begin(1);
      nir_def *offset = nir_iadd(&b, l.counter, start_a[0]);
      offset = nir_iadd(&b, offset, nir_load_subgroup_invocation(&b));
      nir_def *value = nir_load_agx(
         &b, 4, bits, base, offset,
         .format = bits == 8 ? PIPE_FORMAT_R8_UINT : PIPE_FORMAT_R16_UINT);
      nir_def *factor =
         nir_replicate(&b, nir_u2u16(&b, nir_channel(&b, value, 0)), 8);
      nir_def *product = nir_cmat_muladd_agx(
         &b, factor, factor, l.accumulators[0], .src_type = nir_type_float16,
         .src_type2 = nir_type_float16);
      end(l, {nir_channel(&b, product, 0)}, false);
      store_all(l, limit);
      EXPECT_EQ(optimize(), bits == 8);
   }
}

/* The shader may use the place of the lane after the loop as well */
TEST_F(MatrixAddresses, KeepsValuesUsedAfterTheLoop)
{
   workgroup_starts();

   struct loop l = begin(4);
   std::vector<nir_def *> loads = workgroup_loads(l.counter);
   nir_def *late = nir_iand_imm(&b, nir_load_subgroup_invocation(&b), 6);
   end(l, loads);
   store_all(l, nir_iadd(&b, nir_ishl_imm(&b, late, 11), start_a[0]));

   EXPECT_TRUE(optimize());
   EXPECT_EQ(other_instrs(l.loop), 6u + 2u);
}

/* A loop with an early exit must not execute a guarded read on the
 * zero-iteration path unless the load explicitly allows speculation. */
TEST_F(MatrixAddresses, RespectsGuardedLoads)
{
   for (bool speculate : {false, true}) {
      reset();
      workgroup_starts();
      struct loop l = begin(4, true);
      nir_def *index = load(limit);
      nir_intrinsic_instr *read = nir_def_as_intrinsic(index);
      nir_intrinsic_set_access(
         read, (gl_access_qualifier)(ACCESS_CAN_REORDER |
                                     (speculate ? ACCESS_CAN_SPECULATE : 0)));
      nir_block *body = read->instr.block;
      start_a[0] = nir_iadd(&b, start_a[0], index);
      end(l, workgroup_loads(l.counter));
      store_all(l, limit);

      ASSERT_TRUE(optimize());
      EXPECT_EQ(read->instr.block,
                speculate ? nir_loop_predecessor_block(l.loop) : body);
      EXPECT_EQ(!!(nir_intrinsic_access(read) & ACCESS_IS_SPECULATED),
                speculate);
   }
}

/* A stride that is only known at run time stays a multiply, with one addition
 * in the same instruction.
 */
TEST_F(MatrixAddresses, MultipliesStridesOut)
{
   nir_def *stride = uniform(6);
   nir_def *start = uniform(8);

   struct loop l = begin(4);
   nir_def *row = nir_ushr_imm(&b, nir_load_subgroup_invocation(&b), 2);
   std::vector<nir_def *> loads;

   for (unsigned i = 0; i < 4; ++i) {
      nir_def *element = nir_iadd_imm(&b, nir_iadd(&b, l.counter, row), i);
      nir_def *offset = nir_iadd(&b, nir_imul(&b, element, stride), start);
      loads.push_back(load(nir_ishl_imm(&b, offset, 2)));
   }

   end(l, loads);
   store_all(l, start);

   EXPECT_TRUE(optimize());
   EXPECT_EQ(other_instrs(l.loop), 4u + 2u);
}

/* The inner loop of a tiled product. What the outer loops change is fixed in
 * it, so it belongs between the two.
 */
TEST_F(MatrixAddresses, WorksInsideOtherLoops)
{
   struct loop outer = begin(0);
   nir_def *tile = nir_ishl_imm(&b, outer.counter, 4);
   for (unsigned i = 0; i < 2; ++i) {
      start_a[i] = nir_iadd_imm(&b, tile, 0x10000 * i);
      start_b[i] = nir_iadd(&b, outer.other, start_a[i]);
   }

   struct loop first = begin(4);
   end(first, workgroup_loads(first.counter));
   store_all(first, tile);

   struct loop second = begin(4, true);
   end(second, workgroup_loads(second.counter));
   store_all(second, nir_iadd_imm(&b, tile, 4096));
   end(outer, {});

   EXPECT_TRUE(optimize());
   EXPECT_EQ(other_instrs(first.loop), 6u + 2u);
   EXPECT_EQ(other_instrs(second.loop), 6u + 2u);
}

TEST_F(MatrixAddresses, LeavesOtherShadersAlone)
{
   workgroup_starts();

   struct loop l = begin(4);
   end(l, workgroup_loads(l.counter), false);
   store_all(l, start_a[0]);

   /* A product after the loop does not make it a matrix loop */
   nir_def *factor = nir_vec2(&b, limit, limit);
   nir_def *product = nir_cmat_muladd_agx(
      &b, factor, factor, nir_imm_zero(&b, 8, 32), .src_type = nir_type_int8,
      .src_type2 = nir_type_int8);
   store(nir_trim_vector(&b, product, 4), start_b[0]);

   EXPECT_FALSE(optimize());
}

/* Addresses with nothing in common need a register each. That is not worth it
 * if fewer threads fit then.
 */
TEST_F(MatrixAddresses, KeepsTheThreads)
{
   for (unsigned count : {2, 24}) {
      reset();

      struct loop l = begin(5);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      std::vector<nir_def *> loads;
      nir_def *total = l.counter;

      for (unsigned i = 0; i < count; ++i) {
         nir_def *offset = nir_iadd(
            &b, nir_iand_imm(&b, lane, 3 + 5 * i),
            nir_iadd(&b, l.counter, nir_ushr_imm(&b, lane, 1 + (i & 7))));
         total = nir_iadd(&b, total, load(offset));
      }

      loads.push_back(total);
      end(l, loads);
      store_all(l, limit);

      const unsigned threads =
         agx_occupancy_for_register_count(
            agx_nir_register_demand(b.shader, AGX_ISA_ENCODING_AGX3C))
            .max_threads;

      EXPECT_EQ(optimize(), count == 2);
      EXPECT_GE(agx_occupancy_for_register_count(
                   agx_nir_register_demand(b.shader, AGX_ISA_ENCODING_AGX3C))
                   .max_threads,
                threads);
   }
}

/* The registers that the elements of an accumulator were loaded to become the
 * accumulator, and then the result of the product.
 */
TEST_F(MatrixAddresses, CountsAccumulatorsOnce)
{
   nir_def *elements[8];
   for (unsigned i = 0; i < 8; ++i)
      elements[i] = load(uniform(6 + 2 * i));

   nir_def *factor = nir_vec2(&b, load(uniform(22)), load(uniform(24)));
   nir_def *sum = nir_cmat_muladd_agx(
      &b, factor, factor, nir_vec(&b, elements, 8), .src_type = nir_type_int8,
      .src_type2 = nir_type_int8);
   store(nir_channel(&b, sum, 0), limit);

   /* 16 halves for the accumulator, 4 for the factor, and one in reserve */
   EXPECT_EQ(agx_nir_register_demand(b.shader, AGX_ISA_ENCODING_AGX3C),
             16u + 4u + 1u);
}

/* Sums, products and shifts of everything there is, with parts in common */
TEST_F(MatrixAddresses, KeepsAnyAddress)
{
   std::mt19937 random(1);
   unsigned improved = 0;

   for (unsigned trial = 0; trial < 400; ++trial) {
      reset();
      nir_def *outside = nir_iadd_imm(&b, uniform(6), random() & 0x1ffff);
      const unsigned nr_products = 1 + random() % 4;
      struct loop l = begin(nr_products, random() & 1);
      nir_def *lane = nir_load_subgroup_invocation(&b);

      std::vector<nir_def *> pool = {
         l.counter,
         l.other,
         outside,
         uniform(8),
         nir_iand_imm(&b, lane, 1 + random() % 31),
         nir_ushr_imm(&b, nir_load_subgroup_id(&b), 1),
         nir_iand(&b, lane, l.other),
      };

      const uint32_t constants[] = {
         0,      1,       2,          3,          4,
         5,      16,      31,         32,         0x4000,
         0x8000, 0x10000, 0x80000000, 0xffffffff, (uint32_t)random(),
      };
      auto constant = [&]() {
         return nir_imm_int(&b, constants[random() % ARRAY_SIZE(constants)]);
      };
      auto pick = [&]() {
         /* Prefer the newest ones, to get deep expressions */
         const unsigned n = pool.size();
         return random() % 2 ? pool[random() % n]
                             : pool[n - 1 - random() % MIN2(n, 4u)];
      };

      const unsigned nr_ops = 4 + random() % 28;
      for (unsigned i = 0; i < nr_ops; ++i) {
         switch (random() % 10) {
         case 0:
         case 1:
         case 2:
         case 3:
            pool.push_back(nir_iadd(&b, pick(), pick()));
            break;
         case 4:
            pool.push_back(nir_iadd(&b, pick(), constant()));
            break;
         case 5:
            pool.push_back(nir_isub(&b, pick(), pick()));
            break;
         case 6:
            pool.push_back(nir_ishl(&b, pick(), constant()));
            break;
         case 7:
            pool.push_back(
               nir_imul(&b, pick(), random() & 1 ? pick() : constant()));
            break;
         case 8:
            pool.push_back(
               nir_imadshl_agx(&b, pick(), random() & 1 ? pick() : constant(),
                               pick(), nir_imm_int(&b, random() % 5)));
            break;
         case 9:
            pool.push_back(random() & 1 ? nir_ineg(&b, pick())
                                        : nir_ior(&b, pick(), pick()));
            break;
         }
      }

      std::vector<nir_def *> loads;
      const unsigned nr_loads = 1 + random() % (2 * nr_products);
      for (unsigned i = 0; i < nr_loads; ++i)
         loads.push_back(load(pick()));

      end(l, loads);
      store_all(l, limit);

      const unsigned before = other_instrs(l.loop);
      if (optimize()) {
         agx_nir_opt_licm_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3C, 256,
                                       false);
         nir_opt_cse(b.shader);
         nir_opt_dce(b.shader);
         EXPECT_LT(other_instrs(l.loop), before) << "trial " << trial;
         ++improved;
      }

      if (HasFailure()) {
         nir_print_shader(b.shader, stderr);
         FAIL() << "trial " << trial;
      }
   }

   /* The others have nothing to add up in front of the loop */
   EXPECT_GT(improved, 100u);
}

TEST_F(MatrixAddresses, UnrollsExactInt8Steps)
{
   for (unsigned trips : {255u, 256u, 258u}) {
      for (unsigned cap : {1u, 2u, 4u, 8u}) {
         reset();
         b.shader->info.cs.has_cooperative_matrix = true;
         limit = nir_imm_int(&b, 16 * trips);
         struct loop l = begin(4);
         end(l, int8_step_words(l));
         store_all(l, limit);
         nir_validate_shader(b.shader, "before unrolling");

         const unsigned factor = MIN2(cap, trips % 4 == 0   ? 4u
                                           : trips % 2 == 0 ? 2u
                                                            : 1u);
         unsigned widest = 0;
         ASSERT_EQ(agx_nir_opt_const_loop_unroll(b.shader, cap, &widest),
                   factor > 1);
         EXPECT_EQ(widest, factor > 1 ? factor : 0u);
         nir_validate_shader(b.shader, "after unrolling");
         EXPECT_FALSE(agx_nir_opt_const_loop_unroll(b.shader, cap, nullptr));

         std::vector<nir_intrinsic_instr *> products;
         nir_foreach_block_in_cf_node(block, &l.loop->cf_node) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_cmat_muladd_agx)
                  products.push_back(nir_instr_as_intrinsic(instr));
            }
         }

         /* Every step accumulates onto the one before it */
         ASSERT_EQ(products.size(), 4 * factor);
         for (unsigned i = 4; i < products.size(); ++i)
            EXPECT_EQ(products[i]->src[2].ssa, &products[i - 4]->def);
      }
   }
}

TEST_F(MatrixAddresses, UnrollsPairedRowsOnlyWithSharedLoads)
{
   for (unsigned count : {8u, 12u, 16u}) {
      reset();
      b.shader->info.cs.has_cooperative_matrix = true;
      limit = nir_imm_int(&b, 4096);
      struct loop l = begin(8);
      auto words = int8_step_words(l);
      for (unsigned i = 8; i < count; ++i) {
         nir_def *ptr = nir_iadd(&b, base, nir_u2u64(&b, l.counter));
         words.push_back(nir_load_global(&b, 1, 32,
                                         nir_iadd_imm(&b, ptr, 4096 * i),
                                         .align_mul = 4));
      }
      end(l, words);
      store_all(l, limit);
      unsigned widest = 0;
      EXPECT_EQ(agx_nir_opt_const_loop_unroll(b.shader, 8, &widest), count == 12);
      EXPECT_EQ(widest, count == 12 ? 8u : 0u);
      nir_validate_shader(b.shader, "shared matrix step");
   }
}

TEST_F(MatrixAddresses, KeepsOtherLaneOperationsAndGuardedLoops)
{
   enum {
      None,
      Barrier,
      EarlyExit,
      Volatile,
      Narrow,
      Wide,
      DontUnroll,
      Dynamic
   };
   for (auto mode : {None, Barrier, EarlyExit, Volatile, Narrow, Wide,
                     DontUnroll, Dynamic}) {
      reset();
      b.shader->info.cs.has_cooperative_matrix = true;
      if (mode != Dynamic)
         limit = nir_imm_int(&b, 4096);
      struct loop l = begin(mode == Wide ? 5 : mode == Narrow ? 1 : 4);
      if (mode == DontUnroll)
         l.loop->control = nir_loop_control_dont_unroll;
      if (mode == Barrier)
         nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                     .memory_scope = SCOPE_SUBGROUP);
      if (mode == EarlyExit)
         nir_break_if(&b, nir_ieq_imm(&b, l.counter, 240));
      end(l, int8_step_words(
                l, mode == Volatile ? ACCESS_VOLATILE : ACCESS_NON_WRITEABLE));
      nir_validate_shader(b.shader, "matrix loop exclusion");
      EXPECT_EQ(agx_nir_opt_const_loop_unroll(b.shader, 8, nullptr),
                mode == None)
         << mode;
   }
}
