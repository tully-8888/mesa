/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT */

/* The M5 mesh lowering ends a workgroup with passes over its outputs in
 * threadgroup memory: culled primitives are dropped, and per-primitive words
 * move to vertices of their own. Run lowered meshes on the CPU, all lanes in
 * step, and check that they export the mesh the API body wrote: primitives in
 * order, the words of every corner, and the words of each primitive on its
 * provoking vertex.
 *
 * The machine also looks for races: accesses of two lanes to the same byte
 * that no barrier orders, other than reads, atomics or stores of one value.
 * Lanes of one SIMD group need any barrier between them, lanes of two SIMD
 * groups a rendezvous of the workgroup, and an export only sees what a
 * rendezvous published. */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bitset>
#include <random>
#include <string>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir_agx3c_mesh.h"
}

namespace {

constexpr unsigned MAX_LANES = 128;
using lanes = std::bitset<MAX_LANES>;
using words = std::vector<uint32_t>;

struct mesh {
   mesa_prim type;
   unsigned threads, max_vertices, max_primitives;
   /* User words per vertex and per primitive. */
   unsigned vertex_words, primitive_words;
   bool cull, provoking_last;

   unsigned vertices, primitives;
   std::vector<words> vertex, primitive; /* [word][vertex or primitive] */
   words index, culled;

   unsigned corners() const
   {
      return type == MESA_PRIM_POINTS ? 1 : type == MESA_PRIM_LINES ? 2 : 3;
   }

   /* Position (and point size) come before the user words. */
   unsigned slot(unsigned word, unsigned *component) const
   {
      const unsigned fixed = type == MESA_PRIM_POINTS ? 5 : 4;
      if (word < fixed) {
         *component = word % 4;
         return word < 4 ? VARYING_SLOT_POS : VARYING_SLOT_PSIZ;
      }
      *component = (word - fixed) % 4;
      return VARYING_SLOT_VAR0 + (word - fixed) / 4;
   }
};

/* Random counts, words and indices. Few distinct primitive words make
 * primitives with a common provoking vertex agree now and then. */
void
fill(mesh &m, std::mt19937 &rng, unsigned distinct)
{
   auto below = [&](unsigned n) { return (unsigned)(rng() % n); };
   m.vertex.assign(m.vertex_words + (m.type == MESA_PRIM_POINTS ? 5 : 4),
                   words(m.max_vertices));
   for (words &w : m.vertex) {
      for (uint32_t &x : w)
         x = rng();
   }
   m.primitive.assign(m.primitive_words, words(m.max_primitives));
   for (words &w : m.primitive) {
      for (uint32_t &x : w)
         x = distinct ? 0x1000 + below(distinct) : rng();
   }
   m.index.resize(m.corners() * m.max_primitives);
   for (uint32_t &i : m.index)
      i = below(m.vertices);
   m.culled.resize(m.max_primitives);
   for (uint32_t &c : m.culled)
      c = m.cull && below(3) == 0;
}

nir_def *
load(nir_builder *b, const words &table, nir_def *i)
{
   nir_def *base = nir_imm_int64(b, (int64_t)(uintptr_t)table.data());
   return nir_load_global(b, 1, 32,
      nir_iadd(b, base, nir_u2u64(b, nir_imul_imm(b, i, 4))), .align_mul = 4);
}

nir_shader *
build(const mesh &m)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "mesh epilogue");
   nir_shader *s = b.shader;
   s->info.io_lowered = true;
   s->info.workgroup_size[0] = m.threads;
   s->info.workgroup_size[1] = s->info.workgroup_size[2] = 1;
   s->info.mesh.max_vertices_out = m.max_vertices;
   s->info.mesh.max_primitives_out = m.max_primitives;
   s->info.mesh.primitive_type = m.type;
   s->info.outputs_written = VARYING_BIT_PRIMITIVE_INDICES;
   s->info.per_primitive_outputs = VARYING_BIT_PRIMITIVE_INDICES;

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, m.vertices),
      nir_imm_int(&b, m.primitives), nir_imm_int(&b, 0));
   for (unsigned base = 0; base < m.max_vertices; base += m.threads) {
      nir_def *i = nir_iadd_imm(&b, lane, base);
      nir_push_if(&b, nir_ult_imm(&b, i, m.vertices));
      for (unsigned w = 0; w < m.vertex.size(); ++w) {
         unsigned component;
         const unsigned slot = m.slot(w, &component);
         s->info.outputs_written |= BITFIELD64_BIT(slot);
         nir_store_per_vertex_output(&b, load(&b, m.vertex[w], i), i,
            nir_imm_int(&b, 0), .write_mask = 1, .component = component,
            .src_type = nir_type_uint32,
            .io_semantics = {.location = slot, .num_slots = 1});
      }
      nir_pop_if(&b, NULL);
   }

   auto store = [&](nir_def *value, nir_def *i, unsigned slot, unsigned component) {
      s->info.outputs_written |= BITFIELD64_BIT(slot);
      s->info.per_primitive_outputs |= BITFIELD64_BIT(slot);
      nir_store_per_primitive_output(&b, value, i, nir_imm_int(&b, 0),
         .write_mask = 1, .component = component, .src_type = nir_type_uint32,
         .io_semantics = {.location = slot, .num_slots = 1});
   };
   for (unsigned base = 0; base < m.max_primitives; base += m.threads) {
      nir_def *i = nir_iadd_imm(&b, lane, base);
      nir_push_if(&b, nir_ult_imm(&b, i, m.primitives));
      for (unsigned c = 0; c < m.corners(); ++c) {
         store(load(&b, m.index, nir_iadd_imm(&b, nir_imul_imm(&b, i, m.corners()), c)),
               i, VARYING_SLOT_PRIMITIVE_INDICES, c);
      }
      for (unsigned w = 0; w < m.primitive_words; ++w)
         store(load(&b, m.primitive[w], i), i, VARYING_SLOT_VAR16 + w / 4, w % 4);
      if (m.cull)
         store(load(&b, m.culled, i), i, VARYING_SLOT_CULL_PRIMITIVE, 0);
      nir_pop_if(&b, NULL);
   }
   return s;
}

class machine {
public:
   /* The first thing that went wrong, if any. */
   std::string error;
   /* What the workgroup exported. */
   unsigned vertices = 0, primitives = 0;
   std::array<uint8_t, 1024> index = {};
   std::vector<words> plane;

   machine(nir_shader *s, const agx_m5_mesh_varyings &varyings_,
           bool provoking_last_)
      : n(s->info.workgroup_size[0]), varyings(varyings_),
        provoking_last(provoking_last_),
        memory(s->info.shared_size), seen(memory.size() * KINDS * GROUPS)
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_index_ssa_defs(impl);
      ssa.resize((size_t)impl->ssa_alloc * n);
      for (unsigned i = 0; i < memory.size(); ++i)
         memory[i] = 0xa5 ^ (i * 7); /* threadgroup memory starts undefined */
      lanes all;
      for (unsigned l = 0; l < n; ++l)
         all.set(l);
      everyone = all;
      run(&impl->body, all);
   }

private:
   static constexpr unsigned GROUPS = MAX_LANES / 32;
   enum kind { READ, WRITE, ATOMIC, KINDS };
   enum { NOBODY = -1, SEVERAL = -2 };
   /* The latest access of one kind to a byte by the lanes of a SIMD group. */
   struct access {
      unsigned step = 0;
      int lane = NOBODY;
   };

   const unsigned n;
   const agx_m5_mesh_varyings &varyings;
   const bool provoking_last;
   lanes everyone, broken, continued;
   std::vector<uint8_t> memory;
   std::vector<access> seen;
   std::vector<std::array<nir_const_value, 4>> ssa;
   std::array<nir_block *, MAX_LANES> previous = {};
   /* Barriers each SIMD group passed, and how many at the last rendezvous. */
   std::array<unsigned, GROUPS> step = {}, rendezvous = {};

   void expect(bool good, const char *what)
   {
      if (!good && error.empty())
         error = what;
   }

   nir_const_value *value(const nir_def *def, unsigned lane)
   {
      return ssa[(size_t)def->index * n + lane].data();
   }

   uint64_t uint(const nir_src &src, unsigned lane, unsigned component = 0)
   {
      return nir_const_value_as_uint(value(src.ssa, lane)[component],
                                     src.ssa->bit_size);
   }

   uint8_t *touch(unsigned lane, unsigned address, unsigned bytes, kind k,
                  const uint8_t *stored = NULL, bool published = false)
   {
      static uint8_t nowhere[32];
      const bool good = address + bytes <= memory.size() &&
                        address % MIN2(bytes, 4) == 0;
      expect(good, "access outside threadgroup memory");
      if (!good)
         return nowhere;
      bool race = false;
      for (unsigned i = address; i < address + bytes; ++i) {
         access *a = &seen[i * KINDS * GROUPS];
         for (unsigned other = 0; other < KINDS; ++other) {
            if (other == k &&
                (k != WRITE || memory[i] == stored[i - address]))
               continue;
            for (unsigned g = 0; g < GROUPS; ++g) {
               const access &e = a[other * GROUPS + g];
               race |= e.lane != NOBODY && e.step >= rendezvous[g] &&
                       (published || (e.lane != (int)lane &&
                                      (g != lane / 32 || e.step == step[g])));
            }
         }
         access &mine = a[k * GROUPS + lane / 32];
         const bool shared = mine.lane != NOBODY && mine.lane != (int)lane &&
                             mine.step == step[lane / 32];
         mine.step = step[lane / 32];
         mine.lane = shared ? (int)SEVERAL : (int)lane;
      }
      expect(!race, published ? "export of an unpublished word" : "race");
      return &memory[address];
   }

   void intrinsic(nir_intrinsic_instr *i, const lanes &active)
   {
      if (i->intrinsic == nir_intrinsic_barrier) {
         const bool all = nir_intrinsic_execution_scope(i) == SCOPE_WORKGROUP;
         expect((nir_intrinsic_memory_modes(i) & nir_var_mem_shared) &&
                nir_intrinsic_execution_scope(i) >= SCOPE_SUBGROUP &&
                (!all || active == everyone), "barrier");
         for (unsigned g = 0; g < GROUPS; ++g) {
            step[g]++;
            if (all)
               rendezvous[g] = step[g];
         }
         return;
      }
      for (unsigned l = 0; l < n; ++l) {
         if (!active.test(l))
            continue;
         nir_const_value *out =
            nir_intrinsic_infos[i->intrinsic].has_dest ? value(&i->def, l) : NULL;
         auto set = [&](uint64_t x) {
            out[0] = nir_const_value_for_raw_uint(x, i->def.bit_size);
         };
         switch (i->intrinsic) {
         case nir_intrinsic_load_local_invocation_index: set(l); break;
         case nir_intrinsic_load_subgroup_invocation: set(l % 32); break;
         case nir_intrinsic_load_subgroup_id: set(l / 32); break;
         case nir_intrinsic_load_provoking_last: set(provoking_last); break;
         case nir_intrinsic_load_uvs_index_agx:
            set(varyings.first[nir_intrinsic_io_semantics(i).location]);
            break;
         case nir_intrinsic_ballot: {
            uint32_t mask = 0;
            for (unsigned o = l / 32 * 32; o < MIN2(n, l / 32 * 32 + 32); ++o)
               mask |= (uint32_t)(active.test(o) && uint(i->src[0], o)) << (o % 32);
            set(mask);
            break;
         }
         case nir_intrinsic_load_global: {
            uint32_t x;
            memcpy(&x, (const void *)(uintptr_t)uint(i->src[0], l), 4);
            set(x);
            break;
         }
         case nir_intrinsic_load_shared: {
            const unsigned bytes = i->def.bit_size / 8;
            const uint8_t *from = touch(l, uint(i->src[0], l) + nir_intrinsic_base(i),
                                        bytes * i->def.num_components, READ);
            for (unsigned c = 0; c < i->def.num_components; ++c) {
               uint64_t x = 0;
               memcpy(&x, from + c * bytes, bytes);
               out[c] = nir_const_value_for_raw_uint(x, i->def.bit_size);
            }
            break;
         }
         case nir_intrinsic_store_shared: {
            const unsigned bytes = i->src[0].ssa->bit_size / 8;
            const unsigned count = i->src[0].ssa->num_components;
            expect(nir_intrinsic_write_mask(i) == BITFIELD_MASK(count),
                   "partial store");
            uint8_t data[32];
            for (unsigned c = 0; c < count; ++c) {
               const uint64_t x = uint(i->src[0], l, c);
               memcpy(data + c * bytes, &x, bytes);
            }
            memcpy(touch(l, uint(i->src[1], l) + nir_intrinsic_base(i),
                         bytes * count, WRITE, data), data, bytes * count);
            break;
         }
         case nir_intrinsic_shared_atomic: {
            expect(nir_intrinsic_atomic_op(i) == nir_atomic_op_umin, "atomic");
            uint8_t *at = touch(l, uint(i->src[0], l) + nir_intrinsic_base(i), 4,
                                ATOMIC);
            uint32_t old;
            memcpy(&old, at, 4);
            const uint32_t now = MIN2(old, (uint32_t)uint(i->src[1], l));
            memcpy(at, &now, 4);
            set(old);
            break;
         }
         case nir_intrinsic_allocate_mesh_uvb_agx:
            primitives = uint(i->src[0], l);
            vertices = uint(i->src[1], l);
            break;
         case nir_intrinsic_store_mesh_uvb_agx: {
            /* Lane l exports word l of the batch. */
            const unsigned target = uint(i->src[0], l), word = (target >> 16) + l;
            const uint8_t *from =
               touch(l, uint(i->src[0], l, 1) + 4 * l, 4, READ, NULL, true);
            if (nir_intrinsic_flags(i)) {
               expect(4 * word + 4 <= index.size(), "index export");
               if (4 * word + 4 <= index.size())
                  memcpy(&index[4 * word], from, 4);
            } else {
               plane.resize(MAX2(plane.size(), (target & 0xffff) + 1), words(256));
               expect(word < 256, "vertex export");
               if (word < 256)
                  memcpy(&plane[target & 0xffff][word], from, 4);
            }
            break;
         }
         default:
            expect(false, nir_intrinsic_infos[i->intrinsic].name);
            break;
         }
      }
   }

   void alu(nir_alu_instr *alu, const lanes &active)
   {
      const nir_op_info &info = nir_op_infos[alu->op];
      unsigned bits = nir_alu_type_get_type_size(info.output_type)
                         ? 0 : alu->def.bit_size;
      for (unsigned i = 0; i < info.num_inputs; ++i) {
         if (!nir_alu_type_get_type_size(info.input_types[i]))
            bits = alu->src[i].src.ssa->bit_size;
      }
      for (unsigned l = 0; l < n; ++l) {
         if (!active.test(l))
            continue;
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
         nir_const_value *ptr[NIR_ALU_MAX_INPUTS];
         for (unsigned i = 0; i < info.num_inputs; ++i) {
            ptr[i] = src[i];
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
               src[i][c] = value(alu->src[i].src.ssa, l)[alu->src[i].swizzle[c]];
         }
         nir_eval_const_opcode(alu->op, value(&alu->def, l), nullptr,
                               alu->def.num_components, bits, ptr, 0);
      }
   }

   void phis(nir_block *block, const lanes &active)
   {
      std::vector<std::array<nir_const_value, 4>> next;
      nir_foreach_phi(phi, block) {
         for (unsigned l = 0; l < n; ++l) {
            next.push_back({});
            nir_foreach_phi_src(src, phi) {
               if (active.test(l) && src->pred == previous[l])
                  std::copy_n(value(src->src.ssa, l), phi->def.num_components,
                              next.back().begin());
            }
         }
      }
      auto from = next.begin();
      nir_foreach_phi(phi, block) {
         for (unsigned l = 0; l < n; ++l, ++from) {
            if (active.test(l))
               std::copy_n(from->begin(), 4, value(&phi->def, l));
         }
      }
   }

   lanes run_block(nir_block *block, lanes active)
   {
      phis(block, active);
      for (unsigned l = 0; l < n; ++l) {
         if (active.test(l))
            previous[l] = block;
      }
      nir_foreach_instr(in, block) {
         switch (in->type) {
         case nir_instr_type_alu:
            alu(nir_instr_as_alu(in), active);
            break;
         case nir_instr_type_intrinsic:
            intrinsic(nir_instr_as_intrinsic(in), active);
            break;
         case nir_instr_type_load_const: {
            nir_load_const_instr *c = nir_instr_as_load_const(in);
            for (unsigned l = 0; l < n; ++l)
               std::copy_n(c->value, c->def.num_components, value(&c->def, l));
            break;
         }
         case nir_instr_type_jump:
            expect(nir_instr_as_jump(in)->type == nir_jump_break ||
                   nir_instr_as_jump(in)->type == nir_jump_continue, "jump");
            (nir_instr_as_jump(in)->type == nir_jump_break ? broken : continued) |= active;
            return lanes();
         case nir_instr_type_phi:
         case nir_instr_type_undef:
         case nir_instr_type_deref: /* of variables since lowered to SSA */
            break;
         default:
            expect(false, "instruction");
            break;
         }
      }
      return active;
   }

   /* Runs the lanes through the list and returns those that reach its end. */
   lanes run(struct exec_list *list, lanes active)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (active.none())
            break;
         if (node->type == nir_cf_node_block) {
            active = run_block(nir_cf_node_as_block(node), active);
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            lanes taken;
            for (unsigned l = 0; l < n; ++l)
               taken.set(l, active.test(l) && uint(nif->condition, l));
            const lanes other = active & ~taken;
            active = run(&nif->then_list, taken);
            active |= run(&nif->else_list, other);
         } else {
            nir_loop *loop = nir_cf_node_as_loop(node);
            expect(!nir_loop_has_continue_construct(loop), "continue construct");
            const lanes outer_broken = broken, outer_continued = continued;
            broken.reset();
            while (active.any()) {
               continued.reset();
               active = run(&loop->body, active);
               active |= continued;
            }
            active = broken;
            broken = outer_broken;
            continued = outer_continued;
         }
      }
      return active;
   }
};

/* Lowers and runs the mesh and compares the export with the API outputs. A
 * primitive has its own words unless the export slots run out, when it can
 * have those of the first primitive with its provoking vertex. */
void
check(const mesh &m, bool slots_run_out = false)
{
   nir_shader *s = build(m);
   struct agx_m5_mesh_varyings v;
   ASSERT_TRUE(agx_m5_mesh_gather_varyings(s, &v));
   ASSERT_TRUE(agx_nir_lower_m5_mesh(s, &v));
   nir_validate_shader(s, "after the M5 mesh lowering");
   const unsigned slots = s->info.mesh.max_vertices_out;
   const machine run(s, v, m.provoking_last);
   ralloc_free(s);
   ASSERT_EQ(run.error, "");
   ASSERT_LE(run.vertices, slots);

   std::vector<unsigned> kept;
   for (unsigned j = 0; j < m.primitives; ++j) {
      if (!m.culled[j])
         kept.push_back(j);
   }
   ASSERT_EQ(run.primitives, kept.size());
   const unsigned corners = m.corners();
   const unsigned provoking = m.provoking_last ? corners - 1 : 0;
   std::array<int, 256> first;
   first.fill(-1);
   unsigned copies = 0;
   for (unsigned k = 0; k < kept.size(); ++k) {
      unsigned source = kept[k];
      if (slots_run_out) {
         auto same = [&](unsigned a, unsigned b) {
            return std::all_of(m.primitive.begin(), m.primitive.end(),
                               [&](const words &w) { return w[a] == w[b]; });
         };
         int &owner = first[m.index[corners * source + provoking]];
         if (owner < 0)
            owner = source;
         else if (!same(owner, source) && m.vertices + copies++ >= slots)
            source = owner;
      }
      for (unsigned c = 0; c < corners; ++c) {
         const unsigned vertex = run.index[corners * k + c];
         ASSERT_LT(vertex, run.vertices);
         for (unsigned w = 0; w < m.vertex.size(); ++w) {
            unsigned component;
            const unsigned slot = m.slot(w, &component);
            const unsigned plane =
               (slot == VARYING_SLOT_POS ? 0 : v.first[slot]) + component;
            ASSERT_EQ(run.plane[plane][vertex],
                      m.vertex[w][m.index[corners * kept[k] + c]])
               << "word " << w << ", corner " << c << " of primitive " << k;
         }
         for (unsigned w = 0; c == provoking && w < m.primitive_words; ++w) {
            ASSERT_EQ(run.plane[v.first[VARYING_SLOT_VAR16 + w / 4] + w % 4][vertex],
                      m.primitive[w][source])
               << "word " << w << " of primitive " << k;
         }
      }
   }
   ASSERT_EQ(slots_run_out, m.vertices + copies > slots);
}

class M5MeshEpilogue : public testing::Test {
protected:
   M5MeshEpilogue() { glsl_type_singleton_init_or_ref(); }
   ~M5MeshEpilogue() { glsl_type_singleton_decref(); }
   std::mt19937 rng{1};
};

} // namespace

/* Every primitive type and vertex form, full and partly filled workgroups of
 * 1 to 128 lanes, with and without culling. */
TEST_F(M5MeshEpilogue, ExportsTheApiMesh)
{
   static const struct {
      mesa_prim type;
      unsigned threads, max_vertices, max_primitives, vertex_words, primitive_words;
   } shapes[] = {
      {MESA_PRIM_TRIANGLES, 128, 64, 126, 4, 1},
      {MESA_PRIM_TRIANGLES, 64, 128, 128, 3, 5},
      {MESA_PRIM_TRIANGLES, 33, 100, 87, 0, 2},
      {MESA_PRIM_TRIANGLES, 1, 64, 126, 1, 1},
      {MESA_PRIM_TRIANGLES, 32, 64, 84, 2, 3},
      {MESA_PRIM_TRIANGLES, 5, 8, 6, 2, 1},
      {MESA_PRIM_TRIANGLES, 32, 64, 126, 4, 0},
      {MESA_PRIM_TRIANGLES, 1, 8, 12, 4, 0}, /* a cube: 9 index words */
      {MESA_PRIM_LINES, 48, 90, 140, 2, 2},
      {MESA_PRIM_LINES, 16, 24, 40, 1, 2},
      {MESA_PRIM_POINTS, 32, 64, 64, 2, 2},
   };
   for (const auto &c : shapes) {
      for (unsigned mode = 0; mode < 8; ++mode) {
         mesh m = {c.type, c.threads, c.max_vertices, c.max_primitives,
                   c.vertex_words, c.primitive_words};
         m.cull = mode & 1;
         m.provoking_last = mode & 2;
         m.vertices = mode & 4 ? 1 + rng() % m.max_vertices : m.max_vertices;
         m.primitives = mode & 4 ? rng() % m.max_primitives : m.max_primitives;
         fill(m, rng, mode & 2 ? 3 : 0);
         SCOPED_TRACE(testing::Message()
            << m.corners() << " corners, " << m.threads << " lanes, "
            << m.vertices << '/' << m.max_vertices << " vertices, "
            << m.primitives << '/' << m.max_primitives << " primitives, mode "
            << mode);
         check(m);
         if (HasFatalFailure())
            return;
      }
   }
}

/* Without a slot left, a primitive takes the words of the first one with its
 * provoking vertex, and nothing is written past the slots. */
TEST_F(M5MeshEpilogue, KeepsSharedVerticesWithoutFreeSlots)
{
   for (unsigned cull = 0; cull < 2; ++cull) {
      mesh m = {MESA_PRIM_TRIANGLES, 128, 250, 200, 1, 2};
      m.cull = cull;
      m.vertices = m.max_vertices;
      m.primitives = m.max_primitives;
      fill(m, rng, 0);
      check(m, true);
      if (HasFatalFailure())
         return;
   }
}
