/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "util/u_dynarray.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * A cooperative matrix of workgroup scope is lowered to shared memory. Every
 * step of a multiply loop stores a tile, waits at a barrier, loads the parts
 * that this subgroup multiplies, and waits at a second barrier before the next
 * step overwrites the tile. The schedulers load an operand shortly before its
 * multiply to hold few registers, which leaves the second barrier behind most
 * of the multiplies: the buffer loads of the next step cannot start before the
 * slowest subgroup got there.
 *
 * The second barrier only has to follow the loads. Do all of them first, then
 * the barrier, then the multiplies, so that the next step overlaps them.
 *
 * The operands of a whole step are live at once then, which costs threads.
 */

static bool
is_multiply(const agx_instr *I)
{
   return I->op == AGX_OPCODE_MATMAD16_AGX3 || I->op == AGX_OPCODE_MATMAD8_AGX3;
}

/* Let `second` pass the multiplies between `first` and itself. `defined` holds
 * the time of definition of the values defined in such a range, and `now`
 * advances through all of them. */
static bool
advance_barrier(unsigned *defined, unsigned *now, agx_instr *first,
                agx_instr *second)
{
   /* Shared loads move up to the last access that has to stay, if nothing they
    * need is defined after it. All accesses keep their order. */
   agx_instr *last = first;
   unsigned last_time = ++*now;
   bool multiplies = false;

   list_for_each_entry_from(agx_instr, I, first->link.next, &second->link,
                            link) {
      bool stays =
         agx_opcodes_info[I->op].schedule_class != AGX_SCHEDULE_CLASS_NONE;

      if (I->op == AGX_OPCODE_LOCAL_LOAD) {
         stays = false;
         agx_foreach_ssa_src(I, s)
            stays |= defined[I->src[s].value] > last_time;
      } else if (!stays) {
         ++*now;
         agx_foreach_ssa_dest(I, d)
            defined[I->dest[d].value] = *now;
      }

      if (stays) {
         last = I;
         last_time = *now;
         multiplies = false;
      }

      multiplies |= is_multiply(I);
   }

   if (!multiplies)
      return false;

   list_for_each_entry_from_safe(agx_instr, I, last->link.next, &second->link,
                                 link) {
      if (I->op == AGX_OPCODE_LOCAL_LOAD) {
         list_move_to(&I->link, &last->link);
         last = I;
      }
   }

   list_move_to(&second->link, &last->link);
   return true;
}

static bool
advance_barriers(agx_context *ctx)
{
   unsigned *defined = calloc(ctx->alloc, sizeof(*defined));
   unsigned now = 0;
   bool progress = false;

   agx_foreach_block(ctx, block) {
      agx_instr *barrier = NULL;
      bool multiplies = false;

      agx_foreach_instr_in_block_safe(block, I) {
         if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3) {
            /* The multiplies that it passes are up to the next barrier */
            multiplies = barrier && multiplies &&
                         advance_barrier(defined, &now, barrier, I);
            progress |= multiplies;
            barrier = I;
         } else {
            multiplies |= is_multiply(I);
         }
      }
   }

   free(defined);
   return progress;
}

bool
agx_opt_matrix_barrier(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->key->dev.emit_agx3d || ctx->stage != MESA_SHADER_COMPUTE ||
       ctx->is_preamble || ctx->key->is_helper)
      return false;

   bool multiplies = false, barriers = false;
   agx_foreach_instr_global(ctx, I) {
      multiplies |= is_multiply(I);
      barriers |= I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3;
   }
   if (!multiplies || !barriers)
      return false;

   agx_compute_liveness(ctx);
   const unsigned before = agx_calc_register_demand(ctx, false);

   struct util_dynarray order;
   util_dynarray_init(&order, NULL);
   agx_foreach_instr_global(ctx, I)
      util_dynarray_append(&order, I);

   bool progress = advance_barriers(ctx);
   if (progress) {
      agx_compute_liveness(ctx);
      const unsigned after = agx_calc_register_demand(ctx, false);

      if (after > before && after > agx_max_registers_for_occupancy(
                                       AGX3C_MATRIX_LOOP_MIN_THREADS)) {
         agx_instr **I = util_dynarray_begin(&order);
         agx_foreach_block(ctx, block) {
            const unsigned count = list_length(&block->instructions);
            list_inithead(&block->instructions);
            for (unsigned i = 0; i < count; ++i)
               list_addtail(&(*I++)->link, &block->instructions);
         }

         agx_compute_liveness(ctx);
         progress = false;
      }
   }

   util_dynarray_fini(&order);
   return progress;
}
