/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"

/*
 * A loop that multiplies cooperative matrices computes an address for each run
 * of elements that it loads: where the matrix starts, plus the place of the
 * lane in it, plus what the loop has advanced. Only the last part changes from
 * one iteration to the next.
 *
 * Loop-invariant code motion does not see that. The addresses have parts in
 * common, so nir_opt_reassociate() adds the loop counter to one of those, and
 * everything that is added after it changes in the loop too. What is left to
 * move out are the many small pieces of a lane's place in the matrix. Each of
 * them takes a register across the loop, and each iteration still adds them up,
 * next to a handful of multiplies.
 *
 * Take the addresses apart, add up what is fixed in front of the loop, and add
 * what changes last. An address then costs one addition in the loop, and
 * addresses that only differ by a constant share one register across it.
 *
 * All sums are taken modulo 2^32, where neither the order of the additions nor
 * multiplying out a product changes the result.
 */

#define MAX_TERMS 16

/* How many instructions to look through for one address */
#define MAX_STEPS 64

/* value * scale, or value * times * scale */
struct term {
   nir_scalar value, times;
   uint32_t scale;
   bool fixed;
};

struct sum {
   struct term terms[MAX_TERMS];
   unsigned count;
   uint32_t constant;

   /* There were more terms than that */
   bool full;
};

struct address {
   nir_src *src;
   struct sum sum;

   /* The first address with the same terms has the fixed part of all of them,
    * including the smallest of their constants.
    */
   struct address *group;
   uint32_t constant;
   nir_def *fixed;
};

struct matrix_loop {
   nir_block *before;

   /* Values that are the same in every iteration, by SSA index */
   BITSET_WORD *fixed;
};

static bool
is_fixed(const struct matrix_loop *loop, nir_scalar s)
{
   return BITSET_TEST(loop->fixed, s.def->index);
}

static void
add_term(struct sum *sum, const struct matrix_loop *loop, nir_scalar value,
         nir_scalar times, uint32_t scale)
{
   /* Keep the factor that changes first. Otherwise order them, so that equal
    * products are found.
    */
   if (times.def) {
      const bool swap =
         is_fixed(loop, value) != is_fixed(loop, times)
            ? is_fixed(loop, value)
            : (value.def->index > times.def->index ||
               (value.def == times.def && value.comp > times.comp));
      if (swap)
         SWAP(value, times);
   }

   for (unsigned i = 0; i < sum->count; ++i) {
      struct term *term = &sum->terms[i];

      if (nir_scalar_equal(term->value, value) &&
          nir_scalar_equal(term->times, times)) {
         term->scale += scale;
         return;
      }
   }

   if (sum->count == MAX_TERMS) {
      sum->full = true;
      return;
   }

   /* If the first factor is fixed, so is the other one */
   sum->terms[sum->count++] = (struct term){
      .value = value,
      .times = times,
      .scale = scale,
      .fixed = is_fixed(loop, value),
   };
}

static void split(struct sum *sum, const struct matrix_loop *loop, nir_scalar s,
                  uint32_t scale, unsigned *steps);

/* Add a * b * scale to the sum */
static void
split_product(struct sum *sum, const struct matrix_loop *loop, nir_scalar a,
              nir_scalar b, uint32_t scale, unsigned *steps)
{
   if (nir_scalar_is_const(a))
      SWAP(a, b);

   if (nir_scalar_is_const(b)) {
      split(sum, loop, a, scale * nir_scalar_as_uint(b), steps);
      return;
   }

   if (is_fixed(loop, a))
      SWAP(a, b);

   /* Multiply (counter + fixed) * stride out, so that only the product with
    * the counter stays in the loop.
    */
   if (!is_fixed(loop, a) && is_fixed(loop, b)) {
      struct sum factor = {0};
      unsigned changing = 0;
      bool products = false;

      split(&factor, loop, a, scale, steps);

      for (unsigned i = 0; i < factor.count; ++i) {
         changing += !factor.terms[i].fixed;
         products |= factor.terms[i].times.def != NULL;
      }

      if (!factor.full && !products && changing == 1) {
         for (unsigned i = 0; i < factor.count; ++i) {
            add_term(sum, loop, factor.terms[i].value, b,
                     factor.terms[i].scale);
         }

         split(sum, loop, b, factor.constant, steps);
         return;
      }
   }

   add_term(sum, loop, a, b, scale);
}

/* Add s * scale to the sum */
static void
split(struct sum *sum, const struct matrix_loop *loop, nir_scalar s,
      uint32_t scale, unsigned *steps)
{
   if (scale == 0)
      return;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      sum->constant += nir_scalar_as_uint(s) * scale;
      return;
   }

   if (nir_scalar_is_alu(s) && *steps) {
      --*steps;

      switch (nir_scalar_alu_op(s)) {
      case nir_op_iadd:
         split(sum, loop, nir_scalar_chase_alu_src(s, 0), scale, steps);
         split(sum, loop, nir_scalar_chase_alu_src(s, 1), scale, steps);
         return;

      case nir_op_isub:
         split(sum, loop, nir_scalar_chase_alu_src(s, 0), scale, steps);
         split(sum, loop, nir_scalar_chase_alu_src(s, 1), -scale, steps);
         return;

      case nir_op_ineg:
         split(sum, loop, nir_scalar_chase_alu_src(s, 0), -scale, steps);
         return;

      case nir_op_ishl: {
         nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(shift))
            break;

         split(sum, loop, nir_scalar_chase_alu_src(s, 0),
               scale << (nir_scalar_as_uint(shift) & 31), steps);
         return;
      }

      case nir_op_imul:
         split_product(sum, loop, nir_scalar_chase_alu_src(s, 0),
                       nir_scalar_chase_alu_src(s, 1), scale, steps);
         return;

      case nir_op_imadshl_agx: {
         nir_scalar shift = nir_scalar_chase_alu_src(s, 3);
         if (!nir_scalar_is_const(shift))
            break;

         split_product(sum, loop, nir_scalar_chase_alu_src(s, 0),
                       nir_scalar_chase_alu_src(s, 1), scale, steps);
         split(sum, loop, nir_scalar_chase_alu_src(s, 2),
               scale << (nir_scalar_as_uint(shift) & 31), steps);
         return;
      }

      default:
         break;
      }
   }

   add_term(sum, loop, s, (nir_scalar){0}, scale);
}

/* Take the address apart. Returns whether it has both kinds of terms. */
static bool
split_address(struct sum *sum, const struct matrix_loop *loop, nir_def *offset)
{
   unsigned steps = MAX_STEPS;
   split(sum, loop, nir_get_scalar(offset, 0), 1, &steps);
   if (sum->full)
      return false;

   /* Leave out terms that cancelled */
   unsigned count = 0, fixed = 0;
   for (unsigned i = 0; i < sum->count; ++i) {
      if (sum->terms[i].scale) {
         fixed += sum->terms[i].fixed;
         sum->terms[count++] = sum->terms[i];
      }
   }

   sum->count = count;
   return fixed && fixed < count;
}

/* The constant and the order of addition do not affect the group. */
static uint32_t
hash_terms(const void *key)
{
   const struct sum *sum = &((const struct address *)key)->sum;
   uint32_t hash = 0;
   for (unsigned i = 0; i < sum->count; ++i) {
      const struct term *t = &sum->terms[i];
      const uint32_t fields[] = {
         t->value.def->index,
         t->value.comp,
         t->times.def ? t->times.def->index : UINT32_MAX,
         t->times.comp,
         t->scale,
      };
      hash += _mesa_hash_data(fields, sizeof(fields));
   }
   return hash;
}

static bool
same_terms(const void *x, const void *y)
{
   const struct sum *a = &((const struct address *)x)->sum;
   const struct sum *b = &((const struct address *)y)->sum;
   if (a->count != b->count)
      return false;

   for (unsigned i = 0; i < a->count; ++i) {
      bool found = false;

      for (unsigned j = 0; j < b->count && !found; ++j) {
         found = nir_scalar_equal(a->terms[i].value, b->terms[j].value) &&
                 nir_scalar_equal(a->terms[i].times, b->terms[j].times) &&
                 a->terms[i].scale == b->terms[j].scale;
      }

      if (!found)
         return false;
   }

   return true;
}

static bool
mark_source(nir_src *src, void *data)
{
   BITSET_SET((BITSET_WORD *)data, src->ssa->index);
   return true;
}

/* Walk backwards from the invariant terms to their inputs. Moving each
 * definition before its users keeps SSA dominance without recursively
 * cloning arbitrarily deep address expressions.
 */
static void
hoist_terms(nir_loop *loop, const struct matrix_loop *state,
            struct util_dynarray *addresses, BITSET_WORD *needed)
{
   util_dynarray_foreach(addresses, struct address, address) {
      for (unsigned i = 0; i < address->sum.count; ++i) {
         const struct term *term = &address->sum.terms[i];
         if (term->fixed)
            BITSET_SET(needed, term->value.def->index);
         if (term->times.def && is_fixed(state, term->times))
            BITSET_SET(needed, term->times.def->index);
      }
   }

   nir_cursor cursor = nir_after_block(state->before);
   nir_foreach_block_in_cf_node_reverse(block, &loop->cf_node) {
      nir_foreach_instr_reverse_safe(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !BITSET_TEST(needed, def->index))
            continue;

         assert(BITSET_TEST(state->fixed, def->index));
         nir_foreach_src(instr, mark_source, needed);
         nir_instr_set_speculated(instr);
         nir_instr_move(cursor, instr);
         cursor = nir_before_instr(instr);
      }
   }
}

/* sum + value * scale, where there may be no sum yet */
static nir_def *
add_scaled(nir_builder *b, nir_def *sum, nir_def *value, uint32_t scale)
{
   if (!sum)
      return nir_imul_imm(b, value, scale);

   if (scale == 1)
      return nir_iadd(b, value, sum);

   if (scale == UINT32_MAX)
      return nir_isub(b, sum, value);

   /* Additions can shift one side by up to 4 */
   if (util_is_power_of_two_nonzero(scale) && scale <= 16) {
      return nir_imadshl_agx(b, sum, nir_imm_int(b, 1), value,
                             nir_imm_int(b, util_logbase2(scale)));
   }

   return nir_imadshl_agx(b, value, nir_imm_int(b, scale), sum,
                          nir_imm_int(b, 0));
}

/* Add a term that changes, at the cursor */
static nir_def *
add_changing_term(const struct matrix_loop *loop, nir_builder *b, nir_def *sum,
                  const struct term *term)
{
   nir_def *value = nir_channel(b, term->value.def, term->value.comp);
   if (!term->times.def)
      return add_scaled(b, sum, value, term->scale);

   /* If the other factor is fixed, scale it in front of the loop */
   if (is_fixed(loop, term->times)) {
      const nir_cursor cursor = b->cursor;

      b->cursor = nir_after_block(loop->before);
      nir_def *times = term->times.def;
      times =
         nir_imul_imm(b, nir_channel(b, times, term->times.comp), term->scale);
      b->cursor = cursor;

      return sum ? nir_imadshl_agx(b, value, times, sum, nir_imm_int(b, 0))
                 : nir_imul(b, value, times);
   }

   nir_def *times = nir_channel(b, term->times.def, term->times.comp);
   return add_scaled(b, sum, nir_imul(b, value, times), term->scale);
}

/* Add everything up that changes, at the cursor, and the fixed part last */
static nir_def *
add_changing(const struct matrix_loop *loop, nir_builder *b,
             const struct sum *sum, nir_def *fixed)
{
   const struct term *first = NULL;
   unsigned changing = 0;

   /* Start with a term that costs nothing on its own, if there is one */
   for (unsigned i = 0; i < sum->count; ++i) {
      const struct term *term = &sum->terms[i];

      if (!term->fixed) {
         ++changing;
         if (!first || (!term->times.def && term->scale == 1))
            first = term;
      }
   }

   if (changing == 1)
      return add_changing_term(loop, b, fixed, first);

   nir_def *total = add_changing_term(loop, b, NULL, first);
   for (unsigned i = 0; i < sum->count; ++i) {
      if (!sum->terms[i].fixed && &sum->terms[i] != first)
         total = add_changing_term(loop, b, total, &sum->terms[i]);
   }

   return nir_iadd(b, total, fixed);
}

/* Add everything up that is fixed, in front of the loop */
static nir_def *
add_fixed(const struct matrix_loop *loop, nir_builder *b, const struct sum *sum,
          uint32_t constant)
{
   nir_def *total = NULL;
   b->cursor = nir_after_block(loop->before);

   for (unsigned i = 0; i < sum->count; ++i) {
      const struct term *term = &sum->terms[i];
      if (!term->fixed)
         continue;

      nir_def *value = nir_channel(b, term->value.def, term->value.comp);

      if (term->times.def) {
         nir_def *times = term->times.def;
         value = nir_imul(b, value, nir_channel(b, times, term->times.comp));
      }

      total = add_scaled(b, total, value, term->scale);
   }

   return nir_iadd_imm(b, total, constant);
}

static bool
src_is_fixed(nir_src *src, void *data)
{
   return BITSET_TEST((const BITSET_WORD *)data, src->ssa->index);
}

static bool
rewrite_loop(nir_builder *b, nir_loop *nloop, void *mem_ctx)
{
   struct matrix_loop loop = {
      .before = nir_loop_predecessor_block(nloop),
      .fixed =
         ralloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(b->impl->ssa_alloc)),
   };

   /* Nothing can go in front of a loop that is not reached */
   if (nir_block_ends_in_jump(loop.before))
      return false;

   /* What is computed outside of the loop is fixed in it. The same goes for
    * what the loop computes from such values, unless the result depends on
    * where that happens.
    */
   memset(loop.fixed, 0xff,
          BITSET_WORDS(b->impl->ssa_alloc) * sizeof(BITSET_WORD));

   bool byte_inputs = false;
   unsigned half_products = 0;
   struct util_dynarray addresses;
   util_dynarray_init(&addresses, mem_ctx);

   nir_foreach_block_in_cf_node(block, &nloop->cf_node) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);

         if (def && (!nir_instr_can_speculate(instr) ||
                     !nir_foreach_src(instr, src_is_fixed, loop.fixed)))
            BITSET_CLEAR(loop.fixed, def->index);

         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         struct address address = {0};

         switch (intr->intrinsic) {
         case nir_intrinsic_cmat_muladd_agx:
            if (nir_alu_type_get_type_size(nir_intrinsic_src_type(intr)) == 16)
               half_products++;
            byte_inputs |=
               nir_alu_type_get_type_size(nir_intrinsic_src_type(intr)) == 8;
            continue;
         case nir_intrinsic_load_agx:
            byte_inputs |= intr->def.bit_size == 8;
            address.src = &intr->src[1];
            break;
         case nir_intrinsic_store_agx:
            address.src = &intr->src[2];
            break;
         default:
            continue;
         }

         if (address.src->ssa->bit_size != 32 ||
             !split_address(&address.sum, &loop, address.src->ssa))
            continue;

         util_dynarray_append(&addresses, address);
      }
   }

   /* Unrolled half-precision steps can share the fixed terms too. Leave
    * short half-width loops alone: sinking their loads loses overlap.
    */
   if ((!byte_inputs && half_products < 8) ||
       !util_dynarray_num_elements(&addresses, struct address))
      return false;

   /* The array is complete, so pointers into it are stable. */
   struct set *groups = _mesa_set_create(mem_ctx, hash_terms, same_terms);
   util_dynarray_foreach(&addresses, struct address, address) {
      bool found;
      struct set_entry *entry =
         _mesa_set_search_or_add(groups, address, &found);
      struct address *first = (struct address *)entry->key;
      first->constant = found ? MIN2(first->constant, address->sum.constant)
                              : address->sum.constant;
      address->group = first;
   }

   hoist_terms(nloop, &loop, &addresses,
               BITSET_RZALLOC(mem_ctx, b->impl->ssa_alloc));

   util_dynarray_foreach(&addresses, struct address, address) {
      struct address *first = address->group;

      if (!first->fixed)
         first->fixed = add_fixed(&loop, b, &first->sum, first->constant);

      /* The first terms in the same order, for nir_opt_cse() */
      b->cursor = nir_before_src(address->src);
      nir_def *offset = add_changing(&loop, b, &first->sum, first->fixed);
      nir_src_rewrite(
         address->src,
         nir_iadd_imm(b, offset, address->sum.constant - first->constant));
   }

   return true;
}

static bool
is_matrix_multiply(const nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_cmat_muladd_agx;
}

/* The innermost loop around the block if it multiplies matrices, else NULL */
static nir_loop *
matrix_loop_of(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (is_matrix_multiply(instr)) {
         nir_cf_node *node = block->cf_node.parent;
         while (node && node->type != nir_cf_node_loop)
            node = node->parent;

         return node ? nir_cf_node_as_loop(node) : NULL;
      }
   }

   return NULL;
}

static bool
rewrite_addresses(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      struct set *done = _mesa_pointer_set_create(NULL);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_loop *loop = matrix_loop_of(block);

         if (loop && !_mesa_set_search(done, loop)) {
            _mesa_set_add(done, loop);
            void *scratch = ralloc_context(NULL);
            impl_progress |= rewrite_loop(&b, loop, scratch);
            ralloc_free(scratch);
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
      _mesa_set_destroy(done, NULL);
   }

   /* Share the parts that addresses have in common, and drop the old ones */
   if (progress) {
      nir_opt_cse(shader);
      nir_opt_dce(shader);
   }

   return progress;
}

static bool
is_free(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      const nir_op op = nir_instr_as_alu(instr)->op;
      return op == nir_op_mov || nir_op_is_vec(op);
   }

   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;

   default:
      return true;
   }
}

/* Count the instructions that the loops around matrix multiplies are left with
 * after loop-invariant code motion, and estimate the registers of the shader.
 */
static unsigned
count_loop_instrs(nir_shader *shader, enum agx_isa_encoding encoding,
                  unsigned budget, bool cap_rt_compute, unsigned *demand,
                  unsigned *byte_products)
{
   unsigned count = 0;
   *byte_products = 0;

   agx_nir_opt_licm_for_encoding(shader, encoding, budget, cap_rt_compute);
   nir_opt_cse(shader);
   nir_opt_dce(shader);

   nir_foreach_function_impl(impl, shader) {
      struct set *counted = _mesa_pointer_set_create(NULL);
      nir_foreach_block(block, impl) {
         nir_loop *loop = matrix_loop_of(block);
         if (!loop || _mesa_set_search(counted, loop))
            continue;

         _mesa_set_add(counted, loop);
         nir_foreach_block_in_cf_node(inner, &loop->cf_node) {
            nir_foreach_instr(instr, inner) {
               count += !is_free(instr);
               if (is_matrix_multiply(instr) &&
                   nir_alu_type_get_type_size(nir_intrinsic_src_type(
                      nir_instr_as_intrinsic(instr))) == 8)
                  (*byte_products)++;
            }
         }
      }
      _mesa_set_destroy(counted, NULL);
   }

   /* The scheduler can keep the loads together or move each one in front of the
    * multiply that needs it. Take the order that needs fewer registers.
    */
   const unsigned together = agx_nir_register_demand(shader, encoding);
   nir_opt_move(shader, nir_move_load_ssbo | nir_move_copies | nir_move_alu);

   const unsigned moved = agx_nir_register_demand(shader, encoding);
   *demand = MIN2(together, moved);
   return count;
}

bool
agx_nir_opt_matrix_addresses(nir_shader *shader, enum agx_isa_encoding encoding,
                             unsigned budget, bool cap_rt_compute)
{
   bool found = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         if (matrix_loop_of(block)) {
            found = true;
            break;
         }
      }
   }
   if (!found)
      return false;

   /* What is fixed takes a register across the loop for each address, where
    * the pieces may have had none. Try it, and keep it if that makes the loop
    * shorter without excessive register pressure.
    */
   nir_shader *after = nir_shader_clone(NULL, shader);
   bool progress = false;

   if (rewrite_addresses(after)) {
      nir_shader *before = nir_shader_clone(after, shader);
      unsigned demand_before, demand_after, byte_products;
      const unsigned count_before = count_loop_instrs(
         before, encoding, budget, cap_rt_compute, &demand_before, &byte_products);
      const unsigned count_after = count_loop_instrs(
         after, encoding, budget, cap_rt_compute, &demand_after, &byte_products);

      unsigned limit = demand_before;
      if (demand_before <= budget) {
         const struct agx_occupancy occ =
            agx_occupancy_for_register_count(demand_before);
         limit = MIN2(budget, occ.max_registers);

         /* A single paired byte step can afford four extra 32-bit addresses
          * on M5. The next tier still allows 512 threads and hoisting avoids
          * rebuilding the pitch-scaled column addresses on every iteration.
          */
         if (encoding == AGX_ISA_ENCODING_AGX3C && byte_products == 8 &&
             occ.max_threads == 576)
            limit = MIN2(budget, occ.max_registers + 8);
      }

      progress = count_after < count_before && demand_after <= limit;
   }

   ralloc_free(after);

   return progress && rewrite_addresses(shader);
}
