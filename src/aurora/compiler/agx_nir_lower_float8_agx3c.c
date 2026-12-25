/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * Lower scalar FP8 conversions to the ones AGX3C has in hardware. Those work
 * on two values at a time: one instruction rounds two fp32 values to the two
 * bytes of a 16-bit register, another widens both bytes of such a register to
 * fp32 or bfloat16. They round to nearest even and keep subnormals like
 * util/float8.c in every float control mode. Saturation is that of
 * f2e4m3fn_satfn, for both formats: infinity has to be clamped in front.
 *
 * Widening needs no pairing here. Each conversion becomes one lane of the
 * 16-bit value its byte is cut out of, and CSE merges both lanes of a value.
 * Rounding does: two conversions share an instruction where their bytes are
 * used next to each other, in a vector that is stored for example.
 *
 * agx_nir_lower_float8() lowers what is left, in particular E5M2 to fp16,
 * which is a shift.
 */

static bool
is_unpack(nir_op op)
{
   return op == nir_op_e4m3fn2f || op == nir_op_e5m22f;
}

static bool
is_pack(nir_op op)
{
   return op == nir_op_f2e4m3fn || op == nir_op_f2e4m3fn_sat ||
          op == nir_op_f2e4m3fn_satfn || op == nir_op_f2e5m2 ||
          op == nir_op_f2e5m2_sat;
}

static bool
is_narrowing_to_f16(nir_op op)
{
   return op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz;
}

static bool
keeps_low_byte(nir_op op)
{
   return op == nir_op_u2u8 || op == nir_op_i2i8 || op == nir_op_u2u16 ||
          op == nir_op_i2i16 || op == nir_op_u2u32 || op == nir_op_i2i32;
}

/* Find the widest value a byte is cut out of, so that the bytes of one value
 * find each other. Returns the 16 bits around the byte and sets *lane to its
 * place in them.
 */
static nir_def *
half_of_byte(nir_builder *b, nir_scalar byte, unsigned *lane)
{
   nir_scalar s = nir_scalar_chase_movs(byte);
   unsigned shift = 0;

   while (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      unsigned amount = 0;

      switch (op) {
      case nir_op_unpack_32_4x8:
         amount = 8 * s.comp;
         break;
      case nir_op_unpack_32_2x16_split_y:
         amount = 16;
         break;
      case nir_op_unpack_32_2x16_split_x:
         break;
      case nir_op_ushr:
      case nir_op_ishr: {
         const nir_scalar count = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(count))
            goto done;
         amount = nir_scalar_as_uint(count) & (s.def->bit_size - 1);
         break;
      }
      case nir_op_extract_u8:
      case nir_op_extract_i8: {
         const nir_scalar which = nir_scalar_chase_alu_src(s, 1);
         if (shift || !nir_scalar_is_const(which))
            goto done;
         amount = 8 * nir_scalar_as_uint(which);
         break;
      }
      case nir_op_iand: {
         const nir_scalar mask = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(mask) ||
             ((nir_scalar_as_uint(mask) >> shift) & 0xff) != 0xff)
            goto done;
         break;
      }
      default:
         if (!keeps_low_byte(op))
            goto done;
         break;
      }

      /* Stop in front of bits that are not in the source, and of 64-bit
       * sources, whose halves are not worth the detour.
       */
      const nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      if (amount % 8 || shift + amount + 8 > src.def->bit_size ||
          src.def->bit_size > 32)
         break;

      shift += amount;
      s = src;
   }

done:;
   nir_def *value = nir_mov_scalar(b, s);
   *lane = (shift / 8) & 1;

   switch (value->bit_size) {
   case 8:
      return nir_u2u16(b, value);
   case 16:
      return value;
   default:
      assert(value->bit_size == 32);
      return shift >= 16 ? nir_unpack_32_2x16_split_y(b, value)
                         : nir_unpack_32_2x16_split_x(b, value);
   }
}

static nir_def *
unpack_byte(nir_builder *b, nir_op op, nir_scalar byte, bool bf16)
{
   unsigned lane;
   nir_def *half = half_of_byte(b, byte, &lane);

   if (op == nir_op_e4m3fn2f) {
      if (bf16)
         return lane ? nir_unpack_e4m3fn_2x8_bf16_split_y_agx3(b, half)
                     : nir_unpack_e4m3fn_2x8_bf16_split_x_agx3(b, half);
      return lane ? nir_unpack_e4m3fn_2x8_split_y_agx3(b, half)
                  : nir_unpack_e4m3fn_2x8_split_x_agx3(b, half);
   }

   assert(op == nir_op_e5m22f);
   if (bf16)
      return lane ? nir_unpack_e5m2_2x8_bf16_split_y_agx3(b, half)
                  : nir_unpack_e5m2_2x8_bf16_split_x_agx3(b, half);
   return lane ? nir_unpack_e5m2_2x8_split_y_agx3(b, half)
               : nir_unpack_e5m2_2x8_split_x_agx3(b, half);
}

/* Load bytes as words where they are aligned like some and only go into FP8
 * conversions. Otherwise each byte would be taken out of its word first.
 */
static bool
load_words(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_load_global &&
       intr->intrinsic != nir_intrinsic_load_global_constant)
      return false;

   /* The largest size of a word, up to 4, that divides both */
   const unsigned bytes = intr->def.num_components;
   const unsigned word = 1u << (ffs(bytes | nir_intrinsic_align(intr) | 4) - 1);
   if (intr->def.bit_size != 8 || word == 1 || nir_def_is_unused(&intr->def))
      return false;

   /* The address may count elements already. */
   if (intr->intrinsic == nir_intrinsic_load_shared &&
       b->shader->info.shared_element_index_agx)
      return false;

   nir_foreach_use_including_if(use, &intr->def) {
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu ||
          !is_unpack(nir_instr_as_alu(nir_src_use_instr(use))->op))
         return false;
   }

   b->cursor = nir_after_instr(&intr->instr);
   intr->num_components = bytes / word;
   intr->def.num_components = bytes / word;
   intr->def.bit_size = 8 * word;

   nir_def *def = &intr->def;
   nir_def *vec = nir_extract_bits(b, &def, 1, 0, bytes, 8);
   nir_def_rewrite_uses_after_instr(def, vec, nir_def_instr(vec));
   return true;
}

/* f2bf(fp8) is exact, as bfloat16 has every value of both FP8 formats. */
static bool
lower_unpack_bf16(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_f2bf || alu->def.num_components != 1)
      return false;

   const nir_scalar wide =
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   if (!nir_scalar_is_alu(wide) || !is_unpack(nir_scalar_alu_op(wide)))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def,
                   unpack_byte(b, nir_scalar_alu_op(wide),
                               nir_scalar_chase_alu_src(wide, 0), true));
   return true;
}

static bool
lower_unpack(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (!is_unpack(alu->op) || alu->def.num_components != 1)
      return false;

   nir_def *wide = NULL;
   nir_foreach_use_including_if_safe(use, &alu->def) {
      /* E5M2 is the upper half of fp16, so leave that to a shift. */
      if (alu->op == nir_op_e5m22f && !nir_src_is_if(use) &&
          nir_src_use_instr(use)->type == nir_instr_type_alu &&
          is_narrowing_to_f16(nir_instr_as_alu(nir_src_use_instr(use))->op))
         continue;

      if (!wide) {
         b->cursor = nir_before_instr(&alu->instr);
         wide = unpack_byte(
            b, alu->op,
            nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0), false);
      }
      nir_src_rewrite(use, wide);
   }

   return wide != NULL;
}

/* The largest finite value in place of infinity, and any other one as it is */
static nir_def *
clamp_infinity(nir_builder *b, nir_def *x)
{
   const unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_no_fast_math;
   nir_def *is_inf = nir_feq_imm(b, nir_fabs(b, x), INFINITY);
   b->fp_math_ctrl = save;

   return nir_bcsel(b, is_inf, nir_iadd_imm(b, x, -1), x);
}

static nir_def *
pack_src(nir_builder *b, nir_alu_instr *conv)
{
   if (conv->op != nir_op_f2e4m3fn_sat && conv->op != nir_op_f2e5m2_sat)
      return nir_ssa_for_alu_src(b, conv, 0);

   /* Clamp an fp16 value before it is widened, which the pack does itself. The
    * largest one is past the range of both FP8 formats too.
    */
   const nir_scalar x = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src(nir_get_scalar(&conv->def, 0), 0));
   if (nir_scalar_is_alu(x) && nir_scalar_alu_op(x) == nir_op_f2f32) {
      const nir_scalar half = nir_scalar_chase_alu_src(x, 0);
      if (half.def->bit_size == 16)
         return nir_f2f32(b, clamp_infinity(b, nir_mov_scalar(b, half)));
   }

   return clamp_infinity(b, nir_mov_scalar(b, x));
}

/* Convert the sources of lo and hi, if any, with one instruction in front of
 * `place`, and return the two bytes.
 */
static nir_def *
emit_pack(nir_builder *b, nir_alu_instr *lo, nir_alu_instr *hi,
          nir_alu_instr *place)
{
   b->cursor = nir_before_instr(&place->instr);

   nir_def *x = pack_src(b, lo);
   nir_def *y = hi ? pack_src(b, hi) : nir_imm_float(b, 0.0f);
   nir_def *pair;

   switch (lo->op) {
   case nir_op_f2e4m3fn:
      pair = nir_pack_e4m3fn_2x8_split_agx3(b, x, y);
      break;
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
      pair = nir_pack_e4m3fn_satfn_2x8_split_agx3(b, x, y);
      break;
   case nir_op_f2e5m2:
      pair = nir_pack_e5m2_2x8_split_agx3(b, x, y);
      break;
   default:
      assert(lo->op == nir_op_f2e5m2_sat);
      pair = nir_pack_e5m2_satfn_2x8_split_agx3(b, x, y);
      break;
   }

   nir_def_rewrite_uses(&lo->def, nir_u2u8(b, pair));
   if (hi)
      nir_def_rewrite_uses(&hi->def, nir_u2u8(b, nir_ushr_imm(b, pair, 8)));

   return pair;
}

/* Find the conversion in whose place one instruction can do both: the later
 * one if nothing reads the earlier one before that, else the earlier one if the
 * other value is there by then. NULL if there is none.
 */
static nir_alu_instr *
pair_place(nir_alu_instr *x, nir_alu_instr *y)
{
   if (x == y || x->op != y->op || x->instr.block != y->instr.block)
      return NULL;

   nir_alu_instr *first = x->instr.index < y->instr.index ? x : y;
   nir_alu_instr *last = first == x ? y : x;
   bool read_before = false;

   nir_foreach_use_including_if(use, &first->def) {
      /* An if reads no byte, and a phi is read at the end of a block. */
      const nir_instr *user = nir_src_use_instr(use);
      read_before |=
         user->block == first->instr.block &&
         (user->type == nir_instr_type_phi || user->index <= last->instr.index);
   }

   if (!read_before)
      return last;

   /* What this pass has emitted has no index, and could be anywhere. */
   const nir_instr *value = nir_def_instr(last->src[0].src.ssa);
   return value->block != first->instr.block ||
                (value->index && value->index < first->instr.index)
             ? first
             : NULL;
}

/* The FP8 rounding that gives a byte, if it still has to be lowered. */
static nir_alu_instr *
pack_of_byte(nir_scalar byte)
{
   /* Vectors of bytes have been put together in wider types by now. */
   byte = nir_scalar_chase_movs(byte);
   while (nir_scalar_is_alu(byte) && keeps_low_byte(nir_scalar_alu_op(byte)))
      byte = nir_scalar_chase_movs(nir_scalar_chase_alu_src(byte, 0));

   if (!nir_scalar_is_alu(byte) || !is_pack(nir_scalar_alu_op(byte)) ||
       byte.def->num_components != 1)
      return NULL;

   return nir_def_as_alu(byte.def);
}

/* Emit the conversions of two neighbouring bytes, low one first, as a pair.
 * Returns NULL if they are none.
 */
static nir_def *
pack_bytes(nir_builder *b, nir_scalar lo, nir_scalar hi)
{
   nir_alu_instr *x = pack_of_byte(lo);
   nir_alu_instr *y = pack_of_byte(hi);
   nir_alu_instr *place = x && y ? pair_place(x, y) : NULL;

   return place ? emit_pack(b, x, y, place) : NULL;
}

/* Collect the bytes that shifts and ors put together to a value. */
static bool
match_bytes(nir_scalar s, unsigned shift, nir_scalar bytes[4], unsigned depth)
{
   /* Four bytes need at most three ORs and three shifts along a path.
    * Stop before walking an unrelated chain of arbitrary depth. */
   if (depth > 6 || shift >= 32 || !nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_ior:
      return match_bytes(nir_scalar_chase_alu_src(s, 0), shift, bytes,
                         depth + 1) &&
             match_bytes(nir_scalar_chase_alu_src(s, 1), shift, bytes,
                         depth + 1);

   case nir_op_ishl: {
      const nir_scalar count = nir_scalar_chase_alu_src(s, 1);
      return nir_scalar_is_const(count) &&
             match_bytes(
                nir_scalar_chase_alu_src(s, 0),
                shift + (nir_scalar_as_uint(count) & (s.def->bit_size - 1)),
                bytes, depth + 1);
   }

   case nir_op_u2u16:
   case nir_op_u2u32: {
      const nir_scalar byte = nir_scalar_chase_alu_src(s, 0);
      if (byte.def->bit_size != 8 || shift % 8 || bytes[shift / 8].def)
         return false;
      bytes[shift / 8] = byte;
      return true;
   }

   default:
      return false;
   }
}

/* Pair the conversions of bytes that end up next to each other: in a vector,
 * or in one value of two or four bytes, which then is the pairs themselves.
 */
static bool
pair_neighbours(nir_builder *b, nir_alu_instr *alu)
{
   nir_scalar bytes[4] = {{0}};
   bool progress = false;

   if (nir_op_is_vec(alu->op) && alu->def.bit_size == 8) {
      for (unsigned i = 0; i + 1 < alu->def.num_components; i += 2) {
         progress |= pack_bytes(b, nir_get_scalar(&alu->def, i),
                                nir_get_scalar(&alu->def, i + 1)) != NULL;
      }
      return progress;
   }

   if (alu->def.num_components != 1)
      return false;

   const nir_scalar value = nir_get_scalar(&alu->def, 0);
   if (alu->op == nir_op_pack_32_4x8) {
      for (unsigned i = 0; i < 4; ++i)
         bytes[i] = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]);
   } else if (alu->op == nir_op_pack_32_4x8_split) {
      for (unsigned i = 0; i < 4; ++i)
         bytes[i] = nir_scalar_chase_alu_src(value, i);
   } else if (alu->op != nir_op_ior || !match_bytes(value, 0, bytes, 0)) {
      return false;
   }

   const unsigned halves = DIV_ROUND_UP(alu->def.bit_size, 16);
   nir_def *half[2] = {NULL, NULL};
   for (unsigned i = 0; i < 2 * halves; ++i) {
      if (i >= ARRAY_SIZE(bytes) || !bytes[i].def)
         return false;
   }
   for (unsigned i = 0; i < halves; ++i) {
      half[i] = pack_bytes(b, bytes[2 * i], bytes[2 * i + 1]);
      progress |= half[i] != NULL;
   }
   if (!progress)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   for (unsigned i = 0; i < halves; ++i) {
      if (!half[i]) {
         nir_def *lo = nir_u2u16(b, nir_mov_scalar(b, bytes[2 * i]));
         nir_def *hi = nir_u2u16(b, nir_mov_scalar(b, bytes[2 * i + 1]));
         half[i] = nir_ior(b, lo, nir_ishl_imm(b, hi, 8));
      }
   }
   nir_def_rewrite_uses(
      &alu->def,
      halves == 1 ? half[0] : nir_pack_32_2x16_split(b, half[0], half[1]));
   return true;
}

static bool
feeds_unpack(const nir_def *def)
{
   nir_foreach_use(use, def) {
      const nir_instr *user = nir_src_use_instr(use);
      if (user->type == nir_instr_type_alu &&
          is_unpack(nir_instr_as_alu(user)->op))
         return true;
   }

   return false;
}

static bool
lower_packs(nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   /* The original instructions keep their order, which is all pair_place()
    * asks for. A lowered conversion has no uses left and stays until DCE.
    */
   nir_metadata_require(impl, nir_metadata_instr_index);

   /* Backwards, to find a whole word before the parts it is made of */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         if (instr->type == nir_instr_type_alu)
            progress |= pair_neighbours(&b, nir_instr_as_alu(instr));
      }
   }

   /* Any two values that only go through FP8 to be rounded: they come back
    * through a pair as well.
    */
   nir_foreach_block(block, impl) {
      nir_alu_instr *pending = NULL;

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *conv = nir_instr_as_alu(instr);
         if (!is_pack(conv->op) || conv->def.num_components != 1 ||
             !feeds_unpack(&conv->def))
            continue;

         nir_alu_instr *place = pending ? pair_place(pending, conv) : NULL;
         if (place) {
            emit_pack(&b, pending, conv, place);
            progress = true;
            pending = NULL;
         } else {
            pending = conv;
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *conv = nir_instr_as_alu(instr);
         if (is_pack(conv->op) && conv->def.num_components == 1 &&
             !nir_def_is_unused(&conv->def)) {
            emit_pack(&b, conv, NULL, conv);
            progress = true;
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_lower_float8_agx3c(nir_shader *shader)
{
   bool progress = false;

   /* Avoid indexing instructions and matching byte assembly in shaders
    * without FP8 conversions. Round first so values read back can use pairs.
    */
   bool unpack = false;
   nir_foreach_function_impl(impl, shader) {
      bool pack = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_op op = nir_instr_as_alu(instr)->op;
            pack |= is_pack(op);
            unpack |= is_unpack(op);
         }
      }
      if (pack)
         progress |= lower_packs(impl);
      else
         nir_no_progress(impl);
   }

   if (unpack) {
      progress |= nir_shader_intrinsics_pass(shader, load_words,
                                             nir_metadata_control_flow, NULL);
      progress |= nir_shader_alu_pass(shader, lower_unpack_bf16,
                                      nir_metadata_control_flow, NULL);
      progress |= nir_shader_alu_pass(shader, lower_unpack,
                                      nir_metadata_control_flow, NULL);
   }

   if (progress)
      nir_opt_dce(shader);

   return progress;
}
