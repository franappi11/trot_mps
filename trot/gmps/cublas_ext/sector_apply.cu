// The sector engine's site contraction on the exact block sizes, one kernel launch per site step: an XLA FFI custom call
// (trot.gmps.sector_kernel, TROT_SECTOR_KERNEL=1; the design and the modes are documented there).
//
// Inputs (row-major; any equal number of leading batch dimensions, each of the output's size or 1: vmap_method
// "expand_dims", so inputs shared by the walkers, the trial blocks, are read in place, not copied per walker):
//   E        (..., n_in, Pia, Pib, Pik)  float64 or complex128   the input environments
//   Wa       (..., T, Ra, Ca)                                     the walker's alpha blocks of the transitions
//   Wb       (..., T, Rb, Cb)                                     beta
//   F        (..., T, Rk, Ck)                                     the fixed (trial) blocks
//   weights  (..., T)                                             each transition's factor (its sign, times a scale)
//   R        (..., n_labels, Poa, Pob, Pok)                       mode 1 only (anything in mode 0)
//   in_index (T,) int32     the input label each transition reads
//   offsets  (n_slots + 1,) int32, ids (T,) int32   the transitions of every output slot
//   sizes    (T, 6) int32   exact (in_a, out_a, in_b, out_b, in_k, out_k) of every transition
// Attributes: forward (1: W[t] maps rows to columns, the left step; 0: columns to rows, the right step), k_tile (Kt),
//   mode (0 write, 1 dot), group (slots per R label in mode 1).
// Output: mode 0 (..., n_slots, Poa, Pob, Pok), slot s = sum over its transitions t of
//     weights[t] * sum_{a,b,k} E[in_index[t], a, b, k] Ma[a, A] Mb[b, B] Mk[k, K]   (exact sizes, zero elsewhere),
//   with M = W[t] forward and W[t]^T backward; mode 1 (..., n_slots, n_tiles), the dot product of each slot's sum
//   (on tile z of Kt trial columns) with R[slot / group].
//
// One thread block per (batch entry, slot, tile): the slot's transitions in order (deterministic sums), each as three
// small products in shared memory on its exact sizes (the trial leg first, on the tile's columns; then alpha, then
// beta), accumulated into the tile, which is written once. Shared memory: (Poa Pob + Pia Pib + Poa Pib + Pik) Kt +
// Pia Poa + Pib Pob entries (sector_kernel.k_tile keeps it within its budget). No host synchronisation and no scratch
// allocation: command-buffer compatible.
//
// A second target, TrotSectorApply2 (SiteApply2, TROT_SECTOR_KERNEL_VARIANT=2, 2026-11-13), takes the same inputs and
// attributes qmax and min_blocks: the same sums arranged for instruction-level parallelism (quads of 4 columns per
// thread, the tile in registers, 3 barriers per transition, wider tiles); see the comment above SiteApply2.
//
// Build: build.sh (nvcc, the FFI headers of the installed jaxlib), into libtrot_sector_apply.so.

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBatch = 4;

struct Complex {
  double re, im;
};

__device__ __forceinline__ void Zero(double& x) { x = 0.0; }
__device__ __forceinline__ void Zero(Complex& x) {
  x.re = 0.0;
  x.im = 0.0;
}
__device__ __forceinline__ void Fma(double& acc, double a, double b) { acc = fma(a, b, acc); }
__device__ __forceinline__ void Fma(Complex& acc, Complex a, Complex b) {
  acc.re = fma(a.re, b.re, acc.re);
  acc.re = fma(-a.im, b.im, acc.re);
  acc.im = fma(a.re, b.im, acc.im);
  acc.im = fma(a.im, b.re, acc.im);
}
__device__ __forceinline__ double Mul(double a, double b) { return a * b; }
__device__ __forceinline__ Complex Mul(Complex a, Complex b) {
  return Complex{a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
__device__ __forceinline__ void Add(double& acc, double x) { acc += x; }
__device__ __forceinline__ void Add(Complex& acc, Complex x) {
  acc.re += x.re;
  acc.im += x.im;
}

// Variant 4's trial leg on the FP64 tensor cores (sm_80 and later): mma.sync.m8n8k4, D (8 x 8) = A (8 x 4, row major)
// x B (4 x 8, column major) + C, one instruction per warp. A lane holds A[g][t], B[t][g] and C[g][2 t], C[g][2 t + 1]
// (g = lane / 4, t = lane % 4). A complex product takes four of them on the real and imaginary parts.
__device__ __forceinline__ void Mma884(double& c0, double& c1, double a, double b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
               : "+d"(c0), "+d"(c1)
               : "d"(a), "d"(b));
#else
  __trap();
#endif
}

struct MmaAccD {
  double c0, c1;
};
struct MmaAccZ {
  double r0, r1, i0, i1;
};
template <typename T>
struct MmaAccOf;
template <>
struct MmaAccOf<double> {
  using type = MmaAccD;
};
template <>
struct MmaAccOf<Complex> {
  using type = MmaAccZ;
};
__device__ __forceinline__ void MmaZero(MmaAccD& c) {
  c.c0 = 0.0;
  c.c1 = 0.0;
}
__device__ __forceinline__ void MmaZero(MmaAccZ& c) {
  c.r0 = 0.0;
  c.r1 = 0.0;
  c.i0 = 0.0;
  c.i1 = 0.0;
}
__device__ __forceinline__ void MmaStep(MmaAccD& c, double a, double b) { Mma884(c.c0, c.c1, a, b); }
__device__ __forceinline__ void MmaStep(MmaAccZ& c, Complex a, Complex b) {
  Mma884(c.r0, c.r1, a.re, b.re);
  Mma884(c.r0, c.r1, -a.im, b.im);
  Mma884(c.i0, c.i1, a.re, b.im);
  Mma884(c.i0, c.i1, a.im, b.re);
}
__device__ __forceinline__ double MmaOut(const MmaAccD& c, int i) { return i ? c.c1 : c.c0; }
__device__ __forceinline__ Complex MmaOut(const MmaAccZ& c, int i) {
  return i ? Complex{c.r1, c.i1} : Complex{c.r0, c.i0};
}

// Variant 5's accumulators: a complex product as four independent chains (re re, im im, re im, im re; twice the
// instructions in flight of MmaAccZ's two), combined when read; real ones as variant 4's.
struct MmaAccZ4 {
  double rr0, rr1, ii0, ii1, ri0, ri1, ir0, ir1;
};
template <typename T>
struct MmaWideOf;
template <>
struct MmaWideOf<double> {
  using type = MmaAccD;
};
template <>
struct MmaWideOf<Complex> {
  using type = MmaAccZ4;
};
__device__ __forceinline__ void MmaZero(MmaAccZ4& c) {
  c.rr0 = c.rr1 = c.ii0 = c.ii1 = 0.0;
  c.ri0 = c.ri1 = c.ir0 = c.ir1 = 0.0;
}
__device__ __forceinline__ void MmaStep(MmaAccZ4& c, Complex a, Complex b) {
  Mma884(c.rr0, c.rr1, a.re, b.re);
  Mma884(c.ii0, c.ii1, a.im, b.im);
  Mma884(c.ri0, c.ri1, a.re, b.im);
  Mma884(c.ir0, c.ir1, a.im, b.re);
}
__device__ __forceinline__ Complex MmaOut(const MmaAccZ4& c, int i) {
  return i ? Complex{c.rr1 - c.ii1, c.ri1 + c.ir1} : Complex{c.rr0 - c.ii0, c.ri0 + c.ir0};
}

// One entry as one 16-byte access (Complex is 8-byte aligned, so its plain loads are two 8-byte ones; every entry of
// the kernels' buffers and of shared memory sits on a 16-byte boundary). Variant 5.
__device__ __forceinline__ double Ld(const double* p) { return *p; }
__device__ __forceinline__ Complex Ld(const Complex* p) {
  const double2 v = *reinterpret_cast<const double2*>(p);
  return Complex{v.x, v.y};
}
__device__ __forceinline__ void St(double* p, double v) { *p = v; }
__device__ __forceinline__ void St(Complex* p, Complex v) { *reinterpret_cast<double2*>(p) = make_double2(v.re, v.im); }

__device__ __forceinline__ double WarpSum(double x) {
  for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
  return x;
}

// The sum of v over the block (blockDim.x == kThreads), valid in thread 0.
__device__ double BlockSumReal(double v, double* scratch) {
  v = WarpSum(v);
  __syncthreads();  // scratch may still be read from a previous call
  if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  double total = 0.0;
  if (threadIdx.x == 0) {
    for (int w = 0; w < kWarps; ++w) total += scratch[w];
  }
  return total;
}
__device__ __forceinline__ double BlockSum(double v, double* scratch) { return BlockSumReal(v, scratch); }
__device__ __forceinline__ Complex BlockSum(Complex v, double* scratch) {
  const double re = BlockSumReal(v.re, scratch);
  const double im = BlockSumReal(v.im, scratch);
  return Complex{re, im};
}

struct BatchMap {
  int rank;
  int64_t dims[kMaxBatch];
  // per leading dimension, the input's stride (0 where the input has size 1 there)
  int64_t e[kMaxBatch], wa[kMaxBatch], wb[kMaxBatch], f[kMaxBatch], w[kMaxBatch], r[kMaxBatch];
};

struct Geometry {
  int64_t n_slots, n_in, n_t;
  int pia, pib, pik;  // E's padded block
  int poa, pob, pok;  // the output's (mode 0) or R's (mode 1) padded block
  int ra, ca, rb, cb, rk, ck;
  int forward, k_tile, mode, group, n_tiles;
  int lanes_k;  // SiteApply3: lanes per y1 item, along the trial index k (1, 2 or 4)
  int64_t stack_members;  // nonzero when writing a two-point stack with an appended opening
  bool stack_opening;
};

__device__ __forceinline__ int64_t OutputBatch(int64_t n, const Geometry& g) {
  if (g.stack_members == 0) return n;
  if (g.stack_opening) return n * g.stack_members + g.stack_members - 1;
  return n + n / (g.stack_members - 1);  // leave the last member of every walker's stack for the opening
}

__device__ __forceinline__ int Clamp(int x, int hi) { return x < 0 ? 0 : (x > hi ? hi : x); }

template <typename T>
__global__ void __launch_bounds__(kThreads)
    SiteApply(const T* __restrict__ E, const T* __restrict__ Wa, const T* __restrict__ Wb, const T* __restrict__ F,
              const T* __restrict__ weights, const T* __restrict__ R, const int32_t* __restrict__ in_index,
              const int32_t* __restrict__ offsets, const int32_t* __restrict__ ids,
              const int32_t* __restrict__ sizes, BatchMap batch, Geometry g, T* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  __shared__ double scratch[kWarps];
  const int Kt = g.k_tile;
  T* acc = reinterpret_cast<T*>(shared_raw);  // (Poa, Pob, Kt)
  T* y1 = acc + g.poa * g.pob * Kt;           // (ia, ib, Kt): the trial leg
  T* y2 = y1 + g.pia * g.pib * Kt;            // (oa, ib, Kt): then alpha
  T* ma = y2 + g.poa * g.pib * Kt;            // (ia, oa)
  T* mb = ma + g.pia * g.poa;                 // (ib, ob)
  T* mk = mb + g.pib * g.pob;                 // (ik, Kt): the tile's trial columns

  const int64_t slot = static_cast<int64_t>(blockIdx.x) % g.n_slots;
  const int64_t n = static_cast<int64_t>(blockIdx.x) / g.n_slots;
  const int k0 = static_cast<int>(blockIdx.y) * Kt;
  int64_t oe = 0, owa = 0, owb = 0, of = 0, ow = 0, orr = 0;
  {
    int64_t rem = n;
    for (int d = batch.rank - 1; d >= 0; --d) {
      const int64_t i = rem % batch.dims[d];
      rem /= batch.dims[d];
      oe += i * batch.e[d];
      owa += i * batch.wa[d];
      owb += i * batch.wb[d];
      of += i * batch.f[d];
      ow += i * batch.w[d];
      orr += i * batch.r[d];
    }
  }
  const T* e_n = E + oe;
  const T* wa_n = Wa + owa;
  const T* wb_n = Wb + owb;
  const T* f_n = F + of;
  const T* w_n = weights + ow;

  const int acc_size = g.poa * g.pob * Kt;
  for (int i = threadIdx.x; i < acc_size; i += kThreads) Zero(acc[i]);

  // the blocks' sides in the direction's terms bound the exact sizes (bad sizes never read out of range)
  const int lim_ia = min(g.pia, g.forward ? g.ra : g.ca), lim_oa = min(g.poa, g.forward ? g.ca : g.ra);
  const int lim_ib = min(g.pib, g.forward ? g.rb : g.cb), lim_ob = min(g.pob, g.forward ? g.cb : g.rb);
  const int lim_ik = min(g.pik, g.forward ? g.rk : g.ck), lim_ok = min(g.pok, g.forward ? g.ck : g.rk);

  const int first = offsets[slot], last = offsets[slot + 1];
  for (int idx = first; idx < last; ++idx) {
    // everything that decides whether a transition is skipped is the same for every thread of the block
    const int t = ids[idx];
    if (t < 0 || t >= g.n_t) continue;
    const int s = in_index[t];
    if (s < 0 || s >= g.n_in) continue;
    const int32_t* sz = sizes + 6 * static_cast<int64_t>(t);
    const int ia = Clamp(sz[0], lim_ia), oa = Clamp(sz[1], lim_oa);
    const int ib = Clamp(sz[2], lim_ib), ob = Clamp(sz[3], lim_ob);
    const int ik = Clamp(sz[4], lim_ik), ok = Clamp(sz[5], lim_ok);
    const int kt = min(Kt, ok - k0);
    if (kt <= 0 || ia == 0 || oa == 0 || ib == 0 || ob == 0 || ik == 0) continue;
    const T weight = w_n[t];

    __syncthreads();  // the previous transition is done with ma, mb, mk, y1, y2
    const T* wa_t = wa_n + static_cast<int64_t>(t) * g.ra * g.ca;
    for (int e = threadIdx.x; e < ia * oa; e += kThreads) {
      const int i = e / oa, o = e - i * oa;
      ma[e] = g.forward ? wa_t[i * g.ca + o] : wa_t[o * g.ca + i];
    }
    const T* wb_t = wb_n + static_cast<int64_t>(t) * g.rb * g.cb;
    for (int e = threadIdx.x; e < ib * ob; e += kThreads) {
      const int i = e / ob, o = e - i * ob;
      mb[e] = g.forward ? wb_t[i * g.cb + o] : wb_t[o * g.cb + i];
    }
    const T* f_t = f_n + static_cast<int64_t>(t) * g.rk * g.ck;
    for (int e = threadIdx.x; e < ik * kt; e += kThreads) {
      const int k = e / kt, j = e - k * kt;
      mk[k * Kt + j] = g.forward ? f_t[static_cast<int64_t>(k) * g.ck + k0 + j]
                                 : f_t[static_cast<int64_t>(k0 + j) * g.ck + k];
    }
    __syncthreads();

    // y1[a, b, j] = sum_k E[s, a, b, k] Mk[k, k0 + j]
    const T* e_s = e_n + static_cast<int64_t>(s) * g.pia * g.pib * g.pik;
    for (int e = threadIdx.x; e < ia * ib * kt; e += kThreads) {
      const int j = e % kt, ab = e / kt;
      const int b = ab % ib, a = ab / ib;
      const T* row = e_s + (static_cast<int64_t>(a) * g.pib + b) * g.pik;
      T sum;
      Zero(sum);
      for (int k = 0; k < ik; ++k) Fma(sum, row[k], mk[k * Kt + j]);
      y1[(a * ib + b) * Kt + j] = sum;
    }
    __syncthreads();

    // y2[A, b, j] = sum_a Ma[a, A] y1[a, b, j]
    for (int e = threadIdx.x; e < oa * ib * kt; e += kThreads) {
      const int j = e % kt, Ab = e / kt;
      const int b = Ab % ib, A = Ab / ib;
      T sum;
      Zero(sum);
      for (int a = 0; a < ia; ++a) Fma(sum, ma[a * oa + A], y1[(a * ib + b) * Kt + j]);
      y2[(A * ib + b) * Kt + j] = sum;
    }
    __syncthreads();

    // acc[A, B, j] += weight sum_b Mb[b, B] y2[A, b, j]
    for (int e = threadIdx.x; e < oa * ob * kt; e += kThreads) {
      const int j = e % kt, AB = e / kt;
      const int B = AB % ob, A = AB / ob;
      T sum;
      Zero(sum);
      for (int b = 0; b < ib; ++b) Fma(sum, mb[b * ob + B], y2[(A * ib + b) * Kt + j]);
      Add(acc[(A * g.pob + B) * Kt + j], Mul(weight, sum));
    }
  }
  __syncthreads();

  const int kw = min(Kt, g.pok - k0);
  const int64_t block = static_cast<int64_t>(g.poa) * g.pob * g.pok;
  if (g.mode == 0) {
    T* o = out + (n * g.n_slots + slot) * block;
    for (int e = threadIdx.x; e < g.poa * g.pob * kw; e += kThreads) {
      const int j = e % kw, AB = e / kw;  // AB = A * Pob + B
      o[static_cast<int64_t>(AB) * g.pok + k0 + j] = acc[AB * Kt + j];
    }
  } else {
    const T* r = R + orr + (slot / g.group) * block;
    T sum;
    Zero(sum);
    for (int e = threadIdx.x; e < g.poa * g.pob * kw; e += kThreads) {
      const int j = e % kw, AB = e / kw;
      Fma(sum, acc[AB * Kt + j], r[static_cast<int64_t>(AB) * g.pok + k0 + j]);
    }
    const T total = BlockSum(sum, scratch);
    if (threadIdx.x == 0) out[(n * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Variant 2 (the target trot_sector_apply2, TROT_SECTOR_KERNEL_VARIANT=2): the same sums as SiteApply, every entry's
// in the same order (y1 over k, y2 over a, the tile over b, then weight x sum added per transition), arranged for
// instruction-level parallelism. Nsight Compute on SiteApply (job 7463816) found a warp issuing every 12 cycles, 37% of
// the wait on L1 (the global E read in every step of a single chain of ik dependent FMAs per thread and entry), 102
// registers and 70 KB of shared memory per block (2 blocks per SM), and 4 barriers per transition. Here:
//   * each thread computes a quad, 4 consecutive output trial columns of one row, in each of the three products: every
//     value it loads feeds 4 independent FMA chains;
//   * the lanes of a warp run along the rows that share an operand (y1: the quads of one E row, E broadcast; y2: the
//     alpha output index, y1 broadcast; the tile: the beta output index, y2 broadcast), and a quad's 4 columns are
//     interleaved in shared memory (tile column 4 q + jj at jj nq + q), so neighbouring quads sit in neighbouring banks;
//   * the tile's accumulator is in registers (each thread owns QMAX quads), not in shared memory;
//   * the next transition's alpha and trial blocks are loaded while this one's beta product runs (the beta blocks are
//     double-buffered): 3 barriers per transition;
//   * resident blocks per SM (__launch_bounds__) a template parameter MINB, 2 by default (3 capped the registers at 80
//     and spilled, job 7464991);
//   * the tile is as wide as QMAX x 256 quads and the shared-memory budget allow (sector_kernel.k_tile2): at walker
//     bond 16 / trial bond 256 all 37 trial columns in one tile (SiteApply: 3 tiles of 16, E read 3 times).
// Shared memory (entries): (Pia Pib + Poa Pib + Pik) kp + Pia Poa + 2 Pib Pob, kp = 4 ceil(Kt / 4).

constexpr int kQuad = 4;

// A transition of a block's slot in the block's terms: its id, input label, exact sizes, and the tile's columns kt.
struct Step {
  int t, s, ia, oa, ib, ob, ik, kt;
};

// Reads ids[idx]; false if the block skips it (the same answer in every thread), as SiteApply's checks.
__device__ __forceinline__ bool ReadStep(int idx, const int32_t* __restrict__ ids,
                                         const int32_t* __restrict__ in_index, const int32_t* __restrict__ sizes,
                                         const Geometry& g, int k0, Step* st) {
  const int t = ids[idx];
  if (t < 0 || t >= g.n_t) return false;
  const int s = in_index[t];
  if (s < 0 || s >= g.n_in) return false;
  const int lim_ia = min(g.pia, g.forward ? g.ra : g.ca), lim_oa = min(g.poa, g.forward ? g.ca : g.ra);
  const int lim_ib = min(g.pib, g.forward ? g.rb : g.cb), lim_ob = min(g.pob, g.forward ? g.cb : g.rb);
  const int lim_ik = min(g.pik, g.forward ? g.rk : g.ck), lim_ok = min(g.pok, g.forward ? g.ck : g.rk);
  const int32_t* sz = sizes + 6 * static_cast<int64_t>(t);
  st->t = t;
  st->s = s;
  st->ia = Clamp(sz[0], lim_ia);
  st->oa = Clamp(sz[1], lim_oa);
  st->ib = Clamp(sz[2], lim_ib);
  st->ob = Clamp(sz[3], lim_ob);
  st->ik = Clamp(sz[4], lim_ik);
  st->kt = min(g.k_tile, Clamp(sz[5], lim_ok) - k0);
  return st->kt > 0 && st->ia > 0 && st->oa > 0 && st->ib > 0 && st->ob > 0 && st->ik > 0;
}

// The first transition at or after idx the block takes (last if none), read into st.
__device__ __forceinline__ int NextStep(int idx, int last, const int32_t* __restrict__ ids,
                                        const int32_t* __restrict__ in_index, const int32_t* __restrict__ sizes,
                                        const Geometry& g, int k0, Step* st) {
  while (idx < last && !ReadStep(idx, ids, in_index, sizes, g, k0, st)) ++idx;
  return idx;
}

// A transition's alpha block ma (ia, oa; row stride Poa), beta block mb (ib, ob; row stride Pob) and the tile's trial
// columns mk (ik, kp; column 4 q + jj at jj nq + q, zero from kt on), M = W forward and W^T backward; the global reads
// run along the contiguous index in both directions.
template <typename T>
__device__ __forceinline__ void LoadStep(const Step& st, const Geometry& g, int k0, int nq, int kp,
                                         const T* __restrict__ wa_n, const T* __restrict__ wb_n,
                                         const T* __restrict__ f_n, T* ma, T* mb, T* mk) {
  const int me = threadIdx.x;
  const T* wa_t = wa_n + static_cast<int64_t>(st.t) * g.ra * g.ca;
  const T* wb_t = wb_n + static_cast<int64_t>(st.t) * g.rb * g.cb;
  const T* f_t = f_n + static_cast<int64_t>(st.t) * g.rk * g.ck;
  if (g.forward) {
    for (int e = me; e < st.ia * st.oa; e += kThreads) {
      const int i = e / st.oa, o = e - i * st.oa;
      ma[i * g.poa + o] = wa_t[i * g.ca + o];
    }
    for (int e = me; e < st.ib * st.ob; e += kThreads) {
      const int i = e / st.ob, o = e - i * st.ob;
      mb[i * g.pob + o] = wb_t[i * g.cb + o];
    }
    for (int e = me; e < st.ik * kp; e += kThreads) {
      const int k = e / kp, j = e - k * kp;
      T v;
      Zero(v);
      if (j < st.kt) v = f_t[static_cast<int64_t>(k) * g.ck + k0 + j];
      mk[k * kp + (j & 3) * nq + (j >> 2)] = v;
    }
  } else {
    for (int e = me; e < st.ia * st.oa; e += kThreads) {
      const int o = e / st.ia, i = e - o * st.ia;
      ma[i * g.poa + o] = wa_t[o * g.ca + i];
    }
    for (int e = me; e < st.ib * st.ob; e += kThreads) {
      const int o = e / st.ib, i = e - o * st.ib;
      mb[i * g.pob + o] = wb_t[o * g.cb + i];
    }
    for (int e = me; e < st.ik * kp; e += kThreads) {
      const int j = e / st.ik, k = e - j * st.ik;
      T v;
      Zero(v);
      if (j < st.kt) v = f_t[static_cast<int64_t>(k0 + j) * g.ck + k];
      mk[k * kp + (j & 3) * nq + (j >> 2)] = v;
    }
  }
}

// Owned quad u of a thread: (A, q, B) with u = (A nq + q) Pob + B.
__device__ __forceinline__ void Owned(int u, int nq, int pob, int* A, int* q, int* B) {
  *B = u % pob;
  const int rest = u / pob;
  *q = rest % nq;
  *A = rest / nq;
}

// The tile (owned quads in registers) into the stage (Poa Pob rows, stride rs); the caller synchronises around it.
// (Variants 3 and 4.)
template <typename T, int QMAX>
__device__ __forceinline__ void StageTile(T* stage, const T (&acc)[QMAX][kQuad], int me, int n_own, int nq, int pob,
                                          int rs, int kw) {
#pragma unroll
  for (int i = 0; i < QMAX; ++i) {
    const int u = me + i * kThreads;
    int A, q, B;
    Owned(u, nq, pob, &A, &q, &B);
    if (u < n_own) {
      T* row = stage + (A * pob + B) * rs + kQuad * q;
#pragma unroll
      for (int jj = 0; jj < kQuad; ++jj) {
        if (kQuad * q + jj < kw) row[jj] = acc[i][jj];
      }
    }
  }
}

// The staged tile to the output (o: the slot's block, may be null) and its dot product with R's (r, may be null),
// consecutive lanes on consecutive columns of a row. (Variants 3 and 4.)
template <typename T>
__device__ __forceinline__ T WriteStaged(const T* stage, T* o, const T* r, int rows, int kw, int rs, int pok, int k0,
                                         int me) {
  T sum;
  Zero(sum);
  for (int e = me; e < rows * kw; e += kThreads) {
    const int row = e / kw, j = e - row * kw;
    const T v = stage[row * rs + j];
    const int64_t at = static_cast<int64_t>(row) * pok + k0 + j;
    if (o != nullptr) o[at] = v;
    if (r != nullptr) Fma(sum, v, r[at]);
  }
  return sum;
}

// MMA (variant 4, the targets trot_sector_apply4 and _dual, TROT_SECTOR_KERNEL_VARIANT=4, 2026-11-17): y1, the trial
// leg (80% of the exact work at walker bond 16, 53% at the measurement's bond 64), on the FP64 tensor cores. Nsight
// Compute on YC5 (jobs 7490608/09) found variant 2 at 6-10% of the FP64 FMA peak with 37-38% of the stalls on the E
// reads of y1 (one dependent chain of ik FMAs per thread and entry); here 8 x 8 tiles of y1 (rows a Pib + b, the tile's
// columns) go over the warps, each a loop of mma.sync over k in steps of 4: a lane reads 4 consecutive k of one E row
// per step (64 contiguous bytes for 4 lanes) and one trial entry, and one instruction does 256 FMAs of the warp. The
// alpha and beta legs, the shared memory, the tiles and the outputs are variant 2's. The sums over k are the tensor
// cores' (rounding differences from variant 2's order).
// Variant 4 also writes the tile through shared memory (StageTile / WriteStaged, as variant 3): Nsight Compute on its
// first version (job 7491107) found 61% of the global sectors moved unused, the output written 8 of every 32 bytes (each
// thread its quads across output rows); staged, consecutive lanes write consecutive columns of a row. Its shared memory
// is then at least Poa Pob (kp + 1) entries (TileEntries, sector_kernel._entries4); the dot products (dot mode, the
// dual's proposals) are summed in that order.
template <typename T, int QMAX, int MINB, bool DUAL, bool MMA = false>
__global__ void __launch_bounds__(kThreads, MINB)
    SiteApply2(const T* __restrict__ E, const T* __restrict__ Wa, const T* __restrict__ Wb, const T* __restrict__ F,
               const T* __restrict__ weights, const T* __restrict__ R, const int32_t* __restrict__ in_index,
               const int32_t* __restrict__ offsets, const int32_t* __restrict__ ids,
               const int32_t* __restrict__ sizes, BatchMap batch, Geometry g, T* __restrict__ out,
               T* __restrict__ dots) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  __shared__ double scratch[kWarps];
  const int Kt = g.k_tile, nq = (Kt + kQuad - 1) / kQuad, kp = kQuad * nq;
  T* y1 = reinterpret_cast<T*>(shared_raw);  // (Pia Pib, kp): row a Pib + b, the trial leg
  T* y2 = y1 + g.pia * g.pib * kp;            // (Poa Pib, kp): row A Pib + b, then alpha
  T* mk = y2 + g.poa * g.pib * kp;            // (Pik, kp)
  T* ma = mk + g.pik * kp;                    // (Pia, Poa)
  T* mb = ma + g.pia * g.poa;                 // 2 x (Pib, Pob)
  const int mb_size = g.pib * g.pob;

  const int64_t slot = static_cast<int64_t>(blockIdx.x) % g.n_slots;
  const int64_t n = static_cast<int64_t>(blockIdx.x) / g.n_slots;
  const int k0 = static_cast<int>(blockIdx.y) * Kt;
  int64_t oe = 0, owa = 0, owb = 0, of = 0, ow = 0, orr = 0;
  {
    int64_t rem = n;
    for (int d = batch.rank - 1; d >= 0; --d) {
      const int64_t i = rem % batch.dims[d];
      rem /= batch.dims[d];
      oe += i * batch.e[d];
      owa += i * batch.wa[d];
      owb += i * batch.wb[d];
      of += i * batch.f[d];
      ow += i * batch.w[d];
      orr += i * batch.r[d];
    }
  }
  const T* e_n = E + oe;
  const T* wa_n = Wa + owa;
  const T* wb_n = Wb + owb;
  const T* f_n = F + of;
  const T* w_n = weights + ow;
  const int me = threadIdx.x;
  const int n_own = g.poa * nq * g.pob;  // <= QMAX * kThreads (the handler checks)

  T acc[QMAX][kQuad];
  T acc1[DUAL ? QMAX : 1][kQuad];  // DUAL: the second field's tile (weights[n_t + t])
#pragma unroll
  for (int i = 0; i < QMAX; ++i) {
#pragma unroll
    for (int jj = 0; jj < kQuad; ++jj) {
      Zero(acc[i][jj]);
      if constexpr (DUAL) Zero(acc1[i][jj]);
    }
  }

  const int last = offsets[slot + 1];
  Step cur;
  int idx = NextStep(offsets[slot], last, ids, in_index, sizes, g, k0, &cur);
  int buf = 0;
  if (idx < last) LoadStep(cur, g, k0, nq, kp, wa_n, wb_n, f_n, ma, mb, mk);
  while (idx < last) {
    __syncthreads();  // this transition's blocks are loaded; the previous one's tile update is done with y2
    const int nqt = (cur.kt + kQuad - 1) / kQuad;  // the quads with a column of this transition

    // y1[a, b, j] = sum_k E[s, a, b, k] Mk[k, k0 + j], lanes along the quads of one E row (MMA: on the tensor cores)
    if constexpr (MMA) {
      const T* e_s = e_n + static_cast<int64_t>(cur.s) * g.pia * g.pib * g.pik;
      const int rows = cur.ia * cur.ib, cols = kQuad * nqt;  // the quads variant 2 writes: columns < 4 nqt
      const int n_rt = (rows + 7) >> 3, n_ct = (cols + 7) >> 3;
      const int lane = me & 31, gq = lane >> 2, tq = lane & 3;
      for (int tile = me >> 5; tile < n_rt * n_ct; tile += kWarps) {  // warp-uniform: every lane runs every mma
        const int row0 = (tile / n_ct) << 3, col0 = (tile % n_ct) << 3;
        const int ra_ = row0 + gq;  // the A row (a Pib + b, a < ia, b < ib) this lane reads
        const bool row_ok = ra_ < rows;
        const int a_ = row_ok ? ra_ / cur.ib : 0;
        const int b_ = row_ok ? ra_ - a_ * cur.ib : 0;
        const T* er = e_s + (static_cast<int64_t>(a_) * g.pib + b_) * g.pik;
        const int jb = col0 + gq;  // the B column (tile column) this lane reads
        const bool col_ok = jb < cols;
        const T* mc = mk + (jb & 3) * nq + (jb >> 2);
        typename MmaAccOf<T>::type c;
        MmaZero(c);
        for (int kk = 0; kk < cur.ik; kk += 4) {
          const int k = kk + tq;
          T av, bv;
          Zero(av);
          Zero(bv);
          if (row_ok && k < cur.ik) av = er[k];
          if (col_ok && k < cur.ik) bv = mc[k * kp];
          MmaStep(c, av, bv);
        }
        if (row0 + gq < rows) {
          const int a2 = (row0 + gq) / cur.ib, b2 = row0 + gq - a2 * cur.ib;
          T* y = y1 + (a2 * g.pib + b2) * kp;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = col0 + 2 * tq + i;
            if (j < cols) y[(j & 3) * nq + (j >> 2)] = MmaOut(c, i);
          }
        }
      }
    } else {
      const T* e_s = e_n + static_cast<int64_t>(cur.s) * g.pia * g.pib * g.pik;
      const int rows = cur.ia * cur.ib;
      for (int v = me; v < rows * nqt; v += kThreads) {
        const int q = v % nqt, row = v / nqt;
        const int a = row / cur.ib, b = row - a * cur.ib;
        const T* er = e_s + (static_cast<int64_t>(a) * g.pib + b) * g.pik;
        const T* mq = mk + q;
        T s0, s1, s2, s3;
        Zero(s0);
        Zero(s1);
        Zero(s2);
        Zero(s3);
#pragma unroll 2
        for (int k = 0; k < cur.ik; ++k) {
          const T x = er[k];
          const T* m = mq + k * kp;
          Fma(s0, x, m[0]);
          Fma(s1, x, m[nq]);
          Fma(s2, x, m[2 * nq]);
          Fma(s3, x, m[3 * nq]);
        }
        T* y = y1 + (a * g.pib + b) * kp + q;
        y[0] = s0;
        y[nq] = s1;
        y[2 * nq] = s2;
        y[3 * nq] = s3;
      }
    }
    __syncthreads();

    // y2[A, b, j] = sum_a Ma[a, A] y1[a, b, j], lanes along A
    for (int v = me; v < cur.oa * cur.ib * nqt; v += kThreads) {
      const int A = v % cur.oa, rest = v / cur.oa;
      const int b = rest % cur.ib, q = rest / cur.ib;
      T s0, s1, s2, s3;
      Zero(s0);
      Zero(s1);
      Zero(s2);
      Zero(s3);
      for (int a = 0; a < cur.ia; ++a) {
        const T m = ma[a * g.poa + A];
        const T* y = y1 + (a * g.pib + b) * kp + q;
        Fma(s0, m, y[0]);
        Fma(s1, m, y[nq]);
        Fma(s2, m, y[2 * nq]);
        Fma(s3, m, y[3 * nq]);
      }
      T* z = y2 + (A * g.pib + b) * kp + q;
      z[0] = s0;
      z[nq] = s1;
      z[2 * nq] = s2;
      z[3 * nq] = s3;
    }
    __syncthreads();

    // tile[A, B, j] += weight sum_b Mb[b, B] y2[A, b, j] on the owned quads (lanes along B); meanwhile the next
    // transition's blocks go into ma, mk (no longer read) and the other beta buffer
    Step nxt = cur;
    const int nidx = NextStep(idx + 1, last, ids, in_index, sizes, g, k0, &nxt);
    {
      const T weight = w_n[cur.t];
      T weight1;
      if constexpr (DUAL) {
        weight1 = w_n[g.n_t + cur.t];
      } else {
        Zero(weight1);
      }
      const T* mbb = mb + buf * mb_size;
#pragma unroll
      for (int i = 0; i < QMAX; ++i) {
        const int u = me + i * kThreads;
        int A, q, B;
        Owned(u, nq, g.pob, &A, &q, &B);
        if (u < n_own && A < cur.oa && B < cur.ob && q < nqt) {
          T s0, s1, s2, s3;
          Zero(s0);
          Zero(s1);
          Zero(s2);
          Zero(s3);
          for (int b = 0; b < cur.ib; ++b) {
            const T m = mbb[b * g.pob + B];
            const T* y = y2 + (A * g.pib + b) * kp + q;
            Fma(s0, m, y[0]);
            Fma(s1, m, y[nq]);
            Fma(s2, m, y[2 * nq]);
            Fma(s3, m, y[3 * nq]);
          }
          Add(acc[i][0], Mul(weight, s0));
          Add(acc[i][1], Mul(weight, s1));
          Add(acc[i][2], Mul(weight, s2));
          Add(acc[i][3], Mul(weight, s3));
          if constexpr (DUAL) {
            Add(acc1[i][0], Mul(weight1, s0));
            Add(acc1[i][1], Mul(weight1, s1));
            Add(acc1[i][2], Mul(weight1, s2));
            Add(acc1[i][3], Mul(weight1, s3));
          }
        }
      }
    }
    if (nidx < last) LoadStep(nxt, g, k0, nq, kp, wa_n, wb_n, f_n, ma, mb + (buf ^ 1) * mb_size, mk);
    idx = nidx;
    cur = nxt;
    buf ^= 1;
  }

  const int kw = min(Kt, g.pok - k0);
  const int64_t block = static_cast<int64_t>(g.poa) * g.pob * g.pok;
  if constexpr (MMA) {  // variant 4: the tile through shared memory, consecutive lanes on consecutive columns
    const int rows = g.poa * g.pob, rs = kp + 1;
    T* stage = y1;
    __syncthreads();  // every thread is done with y1, y2 and the blocks: the stage reuses them
    StageTile<T, QMAX>(stage, acc, me, n_own, nq, g.pob, rs, kw);
    __syncthreads();
    if constexpr (DUAL) {
      const T* r = R + orr + slot * block;
      const T sum0 = WriteStaged<T>(stage, out + ((n * 2) * g.n_slots + slot) * block, r, rows, kw, rs, g.pok, k0, me);
      __syncthreads();
      StageTile<T, QMAX>(stage, acc1, me, n_own, nq, g.pob, rs, kw);
      __syncthreads();
      const T sum1 =
          WriteStaged<T>(stage, out + ((n * 2 + 1) * g.n_slots + slot) * block, r, rows, kw, rs, g.pok, k0, me);
      const T total0 = BlockSum(sum0, scratch);
      const T total1 = BlockSum(sum1, scratch);
      if (me == 0) {
        dots[((n * 2) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total0;
        dots[((n * 2 + 1) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total1;
      }
    } else if (g.mode == 0) {
      WriteStaged<T>(stage, out + (OutputBatch(n, g) * g.n_slots + slot) * block, static_cast<const T*>(nullptr),
                     rows, kw, rs, g.pok, k0, me);
    } else {
      const T* r = R + orr + (slot / g.group) * block;
      const T sum = WriteStaged<T>(stage, static_cast<T*>(nullptr), r, rows, kw, rs, g.pok, k0, me);
      const T total = BlockSum(sum, scratch);
      if (me == 0) out[(n * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total;
    }
    return;
  }
  if constexpr (DUAL) {
    // out (..., 2, n_slots, Poa, Pob, Pok): both fields' environments; dots (..., 2, n_slots, n_tiles): each one's
    // tile against R[slot] (the field sweep's two proposals, summed by the caller)
    T* o0 = out + ((n * 2) * g.n_slots + slot) * block;
    T* o1 = out + ((n * 2 + 1) * g.n_slots + slot) * block;
    const T* r = R + orr + slot * block;
    T sum0, sum1;
    Zero(sum0);
    Zero(sum1);
#pragma unroll
    for (int i = 0; i < QMAX; ++i) {
      const int u = me + i * kThreads;
      int A, q, B;
      Owned(u, nq, g.pob, &A, &q, &B);
      if (u < n_own) {
        const int64_t at = (static_cast<int64_t>(A) * g.pob + B) * g.pok + k0 + kQuad * q;
#pragma unroll
        for (int jj = 0; jj < kQuad; ++jj) {
          if (kQuad * q + jj < kw) {
            o0[at + jj] = acc[i][jj];
            o1[at + jj] = acc1[i][jj];
            Fma(sum0, acc[i][jj], r[at + jj]);
            Fma(sum1, acc1[i][jj], r[at + jj]);
          }
        }
      }
    }
    const T total0 = BlockSum(sum0, scratch);
    const T total1 = BlockSum(sum1, scratch);
    if (me == 0) {
      dots[((n * 2) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total0;
      dots[((n * 2 + 1) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total1;
    }
  } else if (g.mode == 0) {
    T* o = out + (OutputBatch(n, g) * g.n_slots + slot) * block;
#pragma unroll
    for (int i = 0; i < QMAX; ++i) {
      const int u = me + i * kThreads;
      int A, q, B;
      Owned(u, nq, g.pob, &A, &q, &B);
      if (u < n_own) {
        T* row = o + (static_cast<int64_t>(A) * g.pob + B) * g.pok + k0 + kQuad * q;
#pragma unroll
        for (int jj = 0; jj < kQuad; ++jj) {
          if (kQuad * q + jj < kw) row[jj] = acc[i][jj];
        }
      }
    }
  } else {
    const T* r = R + orr + (slot / g.group) * block;
    T sum;
    Zero(sum);
#pragma unroll
    for (int i = 0; i < QMAX; ++i) {
      const int u = me + i * kThreads;
      int A, q, B;
      Owned(u, nq, g.pob, &A, &q, &B);
      if (u < n_own) {
        const T* rr = r + (static_cast<int64_t>(A) * g.pob + B) * g.pok + k0 + kQuad * q;
#pragma unroll
        for (int jj = 0; jj < kQuad; ++jj) {
          if (kQuad * q + jj < kw) Fma(sum, acc[i][jj], rr[jj]);
        }
      }
    }
    const T total = BlockSum(sum, scratch);
    if (me == 0) out[(n * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Variant 5 (the targets trot_sector_apply5 and _dual, TROT_SECTOR_KERNEL_VARIANT=5, 2026-11-17): all three legs on the
// FP64 tensor cores. Variant 4 (y1 on mma.sync, the output staged) took the YC5x40 right environments at walker bond 16
// from 153 to 110 ms (200 walkers) and the measurement at bond 64 from 16.6 to 13.6 s (40 walkers, hopping pairs); its
// alpha and beta legs, 20% of the exact work at bond 16 and 47% at bond 64, were still variant 2's quads. Per
// transition:
//   * y1[a, b kt + j] = sum_k E[s, a, b, k] Mk[k, j]: variant 4's 8 x 8 tiles over the warps (rows a ib + b, columns
//     j < kt, k in steps of 4);
//   * y2[A, b rs2 + j] = sum_a Ma[a, A] y1[a, b kt + j]: tiles of rows A and columns n = b kt + j over the warps;
//   * tile[A, B, j] += weight sum_b Mb[b, B] y2[A, b rs2 + j]: units of 8 rows B and 8 columns n = A Kt + j, fixed per
//     warp for the whole slot (unit warp + i kWarps, i < UMAX); each lane keeps its two entries of each unit (C[g][2t],
//     C[g][2t + 1]) in registers across the transitions, the sum over b goes into a fresh fragment and weight x it is
//     added (variant 2's order: the sum, then the weight); no barrier inside the leg;
//   * complex products as four independent real chains (MmaAccZ4);
//   * plain columns (no quads); every shared row stride spread (Spread5) so that an MMA operand's lanes (4 rows t x 8
//     consecutive entries g) read distinct banks; complex entries in 16-byte accesses (Ld / St);
//   * the tile written through shared memory as variant 4's (stage rows Poa Pob of Kt + 1).
// The tile's units, ceil(Pob / 8) x ceil(Poa Kt / 8), must fit UMAX x kWarps (UMAX 1, 2, 4 or 8; 1, 2 or 4 dual: the
// handler checks, sector_kernel.k_tile5 picks Kt). Shared memory (entries): Pia sa1 + Poa sa2 + Pik smk + Pia sma +
// 2 Pib smb (Strides5), or the stage Poa Pob (Kt + 1) if larger. The sums over k, a and b are the tensor cores'
// (rounding differences from variant 2).

// The smallest stride >= s at which 4 rows t x 8 consecutive entries g (complex: 16-byte accesses, 8 lanes per
// wavefront) or 4 x 4 (real: 8-byte accesses, 16 lanes per wavefront) fall into distinct shared-memory banks.
__host__ __device__ __forceinline__ int Spread5(int s, bool complex_) {
  if (complex_) {
    while (s % 8 != 2 && s % 8 != 6) ++s;
  } else {
    while (s % 16 != 4 && s % 16 != 12) ++s;
  }
  return s;
}

// Variant 5's shared-memory strides (entries): y1's rows a (sa1 >= Pib Kt), y2's rows A (sa2 >= Pib rs2) of rows b
// (rs2 >= Kt), the trial block's rows k (smk >= Kt), the alpha block's rows a (sma >= Poa), the beta blocks' rows b
// (smb >= Pob). sector_kernel._entries5 computes the same.
struct Strides5 {
  int sa1, rs2, sa2, smk, sma, smb;
};
__host__ __device__ __forceinline__ Strides5 Strides5Of(const Geometry& g, bool complex_) {
  Strides5 s;
  s.sa1 = Spread5(g.pib * g.k_tile, complex_);
  s.rs2 = Spread5(g.k_tile, complex_);
  s.sa2 = Spread5(g.pib * s.rs2, complex_);
  s.smk = Spread5(g.k_tile, complex_);
  s.sma = Spread5(g.poa, complex_);
  s.smb = Spread5(g.pob, complex_);
  return s;
}

// Variant 5's blocks: ma[a sma + A] (ia x oa), mb[b smb + B] (ib x ob), mk[k smk + j] (ik x kt, only the transition's
// columns: the products read nothing beyond them); M = W forward and W^T backward, the global reads along the
// contiguous index (LoadStep's order).
template <typename T>
__device__ __forceinline__ void LoadStep5(const Step& st, const Geometry& g, int k0, const Strides5& s,
                                          const T* __restrict__ wa_n, const T* __restrict__ wb_n,
                                          const T* __restrict__ f_n, T* ma, T* mb, T* mk) {
  const int me = threadIdx.x;
  const T* wa_t = wa_n + static_cast<int64_t>(st.t) * g.ra * g.ca;
  const T* wb_t = wb_n + static_cast<int64_t>(st.t) * g.rb * g.cb;
  const T* f_t = f_n + static_cast<int64_t>(st.t) * g.rk * g.ck;
  if (g.forward) {
    for (int e = me; e < st.ia * st.oa; e += kThreads) {
      const int i = e / st.oa, o = e - i * st.oa;
      St(ma + i * s.sma + o, Ld(wa_t + i * g.ca + o));
    }
    for (int e = me; e < st.ib * st.ob; e += kThreads) {
      const int i = e / st.ob, o = e - i * st.ob;
      St(mb + i * s.smb + o, Ld(wb_t + i * g.cb + o));
    }
    for (int e = me; e < st.ik * st.kt; e += kThreads) {
      const int k = e / st.kt, j = e - k * st.kt;
      St(mk + k * s.smk + j, Ld(f_t + static_cast<int64_t>(k) * g.ck + k0 + j));
    }
  } else {
    for (int e = me; e < st.ia * st.oa; e += kThreads) {
      const int o = e / st.ia, i = e - o * st.ia;
      St(ma + i * s.sma + o, Ld(wa_t + o * g.ca + i));
    }
    for (int e = me; e < st.ib * st.ob; e += kThreads) {
      const int o = e / st.ib, i = e - o * st.ib;
      St(mb + i * s.smb + o, Ld(wb_t + o * g.cb + i));
    }
    for (int e = me; e < st.ik * st.kt; e += kThreads) {
      const int j = e / st.ik, k = e - j * st.ik;
      St(mk + k * s.smk + j, Ld(f_t + static_cast<int64_t>(k0 + j) * g.ck + k));
    }
  }
}

// The tile (each lane's two entries of its warp's units) into the stage (Poa Pob rows of stride rs, columns j < kw).
template <typename T, int UMAX>
__device__ __forceinline__ void Stage5(T* stage, const T (&acc)[UMAX][2], int warp, int gq, int tq, int n_units,
                                       int n_nt, int Kt, int poa, int pob, int rs, int kw) {
#pragma unroll
  for (int i = 0; i < UMAX; ++i) {
    const int u = warp + i * kWarps;
    if (u < n_units) {
      const int B = ((u / n_nt) << 3) + gq;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int nn = ((u % n_nt) << 3) + 2 * tq + h;
        const int A = nn / Kt, j = nn - A * Kt;
        if (B < pob && A < poa && j < kw) St(stage + (A * pob + B) * rs + j, acc[i][h]);
      }
    }
  }
}

template <typename T, int UMAX, bool DUAL>
__global__ void __launch_bounds__(kThreads, 2)
    SiteApply5(const T* __restrict__ E, const T* __restrict__ Wa, const T* __restrict__ Wb, const T* __restrict__ F,
               const T* __restrict__ weights, const T* __restrict__ R, const int32_t* __restrict__ in_index,
               const int32_t* __restrict__ offsets, const int32_t* __restrict__ ids,
               const int32_t* __restrict__ sizes, BatchMap batch, Geometry g, T* __restrict__ out,
               T* __restrict__ dots) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  __shared__ double scratch[kWarps];
  using Wide = typename MmaWideOf<T>::type;
  const int Kt = g.k_tile;
  const Strides5 s = Strides5Of(g, sizeof(T) == sizeof(Complex));
  T* y1 = reinterpret_cast<T*>(shared_raw);  // (Pia, sa1): y1[a, b kt + j], the trial leg
  T* y2 = y1 + g.pia * s.sa1;                 // (Poa, sa2): y2[A, b rs2 + j], then alpha
  T* mk = y2 + g.poa * s.sa2;                 // (Pik, smk)
  T* ma = mk + g.pik * s.smk;                 // (Pia, sma)
  T* mb = ma + g.pia * s.sma;                 // 2 x (Pib, smb)
  const int mb_size = g.pib * s.smb;

  const int64_t slot = static_cast<int64_t>(blockIdx.x) % g.n_slots;
  const int64_t n = static_cast<int64_t>(blockIdx.x) / g.n_slots;
  const int k0 = static_cast<int>(blockIdx.y) * Kt;
  int64_t oe = 0, owa = 0, owb = 0, of = 0, ow = 0, orr = 0;
  {
    int64_t rem = n;
    for (int d = batch.rank - 1; d >= 0; --d) {
      const int64_t i = rem % batch.dims[d];
      rem /= batch.dims[d];
      oe += i * batch.e[d];
      owa += i * batch.wa[d];
      owb += i * batch.wb[d];
      of += i * batch.f[d];
      ow += i * batch.w[d];
      orr += i * batch.r[d];
    }
  }
  const T* e_n = E + oe;
  const T* wa_n = Wa + owa;
  const T* wb_n = Wb + owb;
  const T* f_n = F + of;
  const T* w_n = weights + ow;
  const int me = threadIdx.x, warp = me >> 5, lane = me & 31, gq = lane >> 2, tq = lane & 3;
  const int n_nt = (g.poa * Kt + 7) >> 3;         // the units' column tiles (n = A Kt + j)
  const int n_units = ((g.pob + 7) >> 3) * n_nt;  // <= UMAX * kWarps (the handler checks)

  T acc[UMAX][2];
  T acc1[DUAL ? UMAX : 1][2];  // DUAL: the second field's tile (weights[n_t + t])
#pragma unroll
  for (int i = 0; i < UMAX; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      Zero(acc[i][h]);
      if constexpr (DUAL) Zero(acc1[i][h]);
    }
  }

  const int last = offsets[slot + 1];
  Step cur;
  int idx = NextStep(offsets[slot], last, ids, in_index, sizes, g, k0, &cur);
  int buf = 0;
  if (idx < last) LoadStep5(cur, g, k0, s, wa_n, wb_n, f_n, ma, mb, mk);
  while (idx < last) {
    __syncthreads();  // this transition's blocks are loaded; the previous one's beta leg is done with y2
    const int kt = cur.kt;

    // y1[a, b kt + j] = sum_k E[s, a, b, k] Mk[k, j]: tiles of rows a ib + b (A operand: E, from global) and columns j
    {
      const T* e_s = e_n + static_cast<int64_t>(cur.s) * g.pia * g.pib * g.pik;
      const int rows = cur.ia * cur.ib;
      const int n_ct = (kt + 7) >> 3, n_tiles = ((rows + 7) >> 3) * n_ct;
      for (int tile = warp; tile < n_tiles; tile += kWarps) {  // warp-uniform: every lane runs every mma
        const int row0 = (tile / n_ct) << 3, col0 = (tile % n_ct) << 3;
        const int r = row0 + gq, jb = col0 + gq;  // this lane's A row and B column; its C row is r too
        const bool row_ok = r < rows, col_ok = jb < kt;
        const int a_ = row_ok ? r / cur.ib : 0, b_ = row_ok ? r - a_ * cur.ib : 0;
        const T* er = e_s + (static_cast<int64_t>(a_) * g.pib + b_) * g.pik;
        const T* mc = mk + (col_ok ? jb : 0);
        Wide c;
        MmaZero(c);
#pragma unroll 2
        for (int kk = 0; kk < cur.ik; kk += 4) {
          const int k = kk + tq;
          T av, bv;
          Zero(av);
          Zero(bv);
          if (row_ok && k < cur.ik) av = Ld(er + k);
          if (col_ok && k < cur.ik) bv = Ld(mc + k * s.smk);
          MmaStep(c, av, bv);
        }
        if (row_ok) {
          T* y = y1 + a_ * s.sa1 + b_ * kt;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int j = col0 + 2 * tq + h;
            if (j < kt) St(y + j, MmaOut(c, h));
          }
        }
      }
    }
    __syncthreads();

    // y2[A, b rs2 + j] = sum_a Ma[a, A] y1[a, b kt + j]: tiles of rows A and columns n = b kt + j
    {
      const int cols = cur.ib * kt;
      const int n_ct = (cols + 7) >> 3, n_tiles = ((cur.oa + 7) >> 3) * n_ct;
      for (int tile = warp; tile < n_tiles; tile += kWarps) {
        const int m0 = (tile / n_ct) << 3, c0 = (tile % n_ct) << 3;
        const int A_ = m0 + gq, nb = c0 + gq;  // this lane's A row (= its C row) and B column
        const bool a_ok = A_ < cur.oa, n_ok = nb < cols;
        const T* mr = ma + (a_ok ? A_ : 0);
        const T* yc = y1 + (n_ok ? nb : 0);
        Wide c;
        MmaZero(c);
#pragma unroll 2
        for (int kk = 0; kk < cur.ia; kk += 4) {
          const int a = kk + tq;
          T av, bv;
          Zero(av);
          Zero(bv);
          if (a_ok && a < cur.ia) av = Ld(mr + a * s.sma);
          if (n_ok && a < cur.ia) bv = Ld(yc + a * s.sa1);
          MmaStep(c, av, bv);
        }
        if (a_ok) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int nn = c0 + 2 * tq + h;
            if (nn < cols) {
              const int b = nn / kt, j = nn - b * kt;
              St(y2 + A_ * s.sa2 + b * s.rs2 + j, MmaOut(c, h));
            }
          }
        }
      }
    }
    __syncthreads();

    // tile[A, B, j] += weight sum_b Mb[b, B] y2[A, b rs2 + j] on the warp's units; then the next transition's blocks go
    // into ma, mk (not read here) and the other beta buffer
    Step nxt = cur;
    const int nidx = NextStep(idx + 1, last, ids, in_index, sizes, g, k0, &nxt);
    {
      const T weight = w_n[cur.t];
      T weight1;
      if constexpr (DUAL) {
        weight1 = w_n[g.n_t + cur.t];
      } else {
        Zero(weight1);
      }
      const T* mbb = mb + buf * mb_size;
#pragma unroll
      for (int i = 0; i < UMAX; ++i) {
        const int u = warp + i * kWarps;
        if (u < n_units) {
          const int m0 = (u / n_nt) << 3, c0 = (u % n_nt) << 3;
          if (m0 < cur.ob && c0 / Kt < cur.oa) {  // warp-uniform: the unit meets this transition's block
            const int B_ = m0 + gq, nb = c0 + gq;  // this lane's A row (= its C row) and B column
            const int A_ = nb / Kt, j_ = nb - A_ * Kt;
            const bool b_ok = B_ < cur.ob, n_ok = A_ < cur.oa && j_ < kt;
            const T* mr = mbb + (b_ok ? B_ : 0);
            const T* yc = y2 + (n_ok ? A_ * s.sa2 + j_ : 0);
            Wide c;
            MmaZero(c);
#pragma unroll 2
            for (int kk = 0; kk < cur.ib; kk += 4) {
              const int b = kk + tq;
              T av, bv;
              Zero(av);
              Zero(bv);
              if (b_ok && b < cur.ib) av = Ld(mr + b * s.smb);
              if (n_ok && b < cur.ib) bv = Ld(yc + b * s.rs2);
              MmaStep(c, av, bv);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const T v = MmaOut(c, h);
              Add(acc[i][h], Mul(weight, v));
              if constexpr (DUAL) Add(acc1[i][h], Mul(weight1, v));
            }
          }
        }
      }
    }
    if (nidx < last) LoadStep5(nxt, g, k0, s, wa_n, wb_n, f_n, ma, mb + (buf ^ 1) * mb_size, mk);
    idx = nidx;
    cur = nxt;
    buf ^= 1;
  }

  // the tile through shared memory (variant 4's outputs), consecutive lanes on consecutive columns of a row
  const int kw = min(Kt, g.pok - k0);
  const int64_t block = static_cast<int64_t>(g.poa) * g.pob * g.pok;
  const int rows = g.poa * g.pob, rs = Kt + 1;
  T* stage = y1;
  __syncthreads();  // every warp is done with y1, y2 and the blocks: the stage reuses them
  Stage5<T, UMAX>(stage, acc, warp, gq, tq, n_units, n_nt, Kt, g.poa, g.pob, rs, kw);
  __syncthreads();
  if constexpr (DUAL) {
    const T* r = R + orr + slot * block;
    const T sum0 = WriteStaged<T>(stage, out + ((n * 2) * g.n_slots + slot) * block, r, rows, kw, rs, g.pok, k0, me);
    __syncthreads();
    Stage5<T, UMAX>(stage, acc1, warp, gq, tq, n_units, n_nt, Kt, g.poa, g.pob, rs, kw);
    __syncthreads();
    const T sum1 =
        WriteStaged<T>(stage, out + ((n * 2 + 1) * g.n_slots + slot) * block, r, rows, kw, rs, g.pok, k0, me);
    const T total0 = BlockSum(sum0, scratch);
    const T total1 = BlockSum(sum1, scratch);
    if (me == 0) {
      dots[((n * 2) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total0;
      dots[((n * 2 + 1) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total1;
    }
  } else if (g.mode == 0) {
    WriteStaged<T>(stage, out + (OutputBatch(n, g) * g.n_slots + slot) * block, static_cast<const T*>(nullptr),
                   rows, kw, rs, g.pok, k0, me);
  } else {
    const T* r = R + orr + (slot / g.group) * block;
    const T sum = WriteStaged<T>(stage, static_cast<T*>(nullptr), r, rows, kw, rs, g.pok, k0, me);
    const T total = BlockSum(sum, scratch);
    if (me == 0) out[(n * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Variant 3 (the targets trot_sector_apply3 and trot_sector_apply3_dual, TROT_SECTOR_KERNEL_VARIANT=3, 2026-11-16):
// SiteApply2 with the memory traffic Nsight Compute found at the measurement's walker bond 64 (job 7481385: blocks
// (20, 20, 37), tiles of 4 trial columns): 72% of the global sectors moved were not used (each lane read its own E
// row, 16 of every 32 bytes, and wrote its quads across rows of the output), shared stores with 12-way bank conflicts,
// 12% of the FP64 peak at 50% of the memory throughput. Here:
//   * y1 takes lanes_k (1, 2 or 4) lanes per item, along k: a group reads lanes_k consecutive E entries of its row
//     (64 contiguous bytes at 4 lanes) and sums its partial products with shuffles; lanes_k = 4 when the tile has one
//     quad (the measurement's tiles), 2 for two, 1 otherwise (the propagation's 37-column tile: unchanged);
//   * the y1 and y2 rows have an odd stride in 16-byte units (kp + 1, and y2's alpha stride made odd), so the lanes
//     of a warp store into different banks;
//   * the tile is written (and, in dot mode, multiplied by R) through shared memory, row by row with consecutive
//     lanes on consecutive columns, instead of each thread writing its quads across output rows.
// The sums: y1's over k in lanes_k interleaved parts added by a butterfly (not the sequential order of variants 1 and
// 2: rounding differences); y2's, the tile's and the dot products' as variant 2's (the dot products in another order).
// Two blocks per SM (__launch_bounds__(256, 2)). Shared memory (entries): Pia Pib rs + Poa sa + Pik kp + Pia Poa
// + 2 Pib Pob, rs = kp + 1, sa = Pib rs (+ 1 if even), at least Poa Pob rs (the output stage).

__device__ __forceinline__ double GroupSumD(double x, unsigned mask, int G) {
  for (int offset = G / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(mask, x, offset);
  return x;
}
__device__ __forceinline__ void GroupSum(double& x, unsigned mask, int G) { x = GroupSumD(x, mask, G); }
__device__ __forceinline__ void GroupSum(Complex& x, unsigned mask, int G) {
  x.re = GroupSumD(x.re, mask, G);
  x.im = GroupSumD(x.im, mask, G);
}

// y1 / y2 strides of variant 3
__host__ __device__ __forceinline__ int RowStride3(int kp) { return kp + 1; }
__host__ __device__ __forceinline__ int AlphaStride3(int pib, int rs) { return pib * rs + ((pib * rs) % 2 == 0 ? 1 : 0); }

template <typename T, int QMAX, bool DUAL>
__global__ void __launch_bounds__(kThreads, 2)
    SiteApply3(const T* __restrict__ E, const T* __restrict__ Wa, const T* __restrict__ Wb, const T* __restrict__ F,
               const T* __restrict__ weights, const T* __restrict__ R, const int32_t* __restrict__ in_index,
               const int32_t* __restrict__ offsets, const int32_t* __restrict__ ids,
               const int32_t* __restrict__ sizes, BatchMap batch, Geometry g, T* __restrict__ out,
               T* __restrict__ dots) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  __shared__ double scratch[kWarps];
  const int Kt = g.k_tile, nq = (Kt + kQuad - 1) / kQuad, kp = kQuad * nq;
  const int rs = RowStride3(kp), sa = AlphaStride3(g.pib, rs);
  T* y1 = reinterpret_cast<T*>(shared_raw);  // (Pia Pib rows, rs): row a Pib + b
  T* y2 = y1 + g.pia * g.pib * rs;            // row A: alpha stride sa, then b rs
  T* mk = y2 + g.poa * sa;                    // (Pik, kp)
  T* ma = mk + g.pik * kp;                    // (Pia, Poa)
  T* mb = ma + g.pia * g.poa;                 // 2 x (Pib, Pob)
  T* stage = y1;                              // after the transitions: the tile, (Poa Pob rows, rs)
  const int mb_size = g.pib * g.pob;

  const int64_t slot = static_cast<int64_t>(blockIdx.x) % g.n_slots;
  const int64_t n = static_cast<int64_t>(blockIdx.x) / g.n_slots;
  const int k0 = static_cast<int>(blockIdx.y) * Kt;
  int64_t oe = 0, owa = 0, owb = 0, of = 0, ow = 0, orr = 0;
  {
    int64_t rem = n;
    for (int d = batch.rank - 1; d >= 0; --d) {
      const int64_t i = rem % batch.dims[d];
      rem /= batch.dims[d];
      oe += i * batch.e[d];
      owa += i * batch.wa[d];
      owb += i * batch.wb[d];
      of += i * batch.f[d];
      ow += i * batch.w[d];
      orr += i * batch.r[d];
    }
  }
  const T* e_n = E + oe;
  const T* wa_n = Wa + owa;
  const T* wb_n = Wb + owb;
  const T* f_n = F + of;
  const T* w_n = weights + ow;
  const int me = threadIdx.x;
  const int n_own = g.poa * nq * g.pob;  // <= QMAX * kThreads (the handler checks)
  const int G = g.lanes_k;               // 1, 2 or 4
  const int lane = me & 31, gl = lane & (G - 1);
  const unsigned gmask = ((1u << G) - 1u) << (lane & ~(G - 1));

  T acc[QMAX][kQuad];
  T acc1[DUAL ? QMAX : 1][kQuad];
#pragma unroll
  for (int i = 0; i < QMAX; ++i) {
#pragma unroll
    for (int jj = 0; jj < kQuad; ++jj) {
      Zero(acc[i][jj]);
      if constexpr (DUAL) Zero(acc1[i][jj]);
    }
  }

  const int last = offsets[slot + 1];
  Step cur;
  int idx = NextStep(offsets[slot], last, ids, in_index, sizes, g, k0, &cur);
  int buf = 0;
  if (idx < last) LoadStep(cur, g, k0, nq, kp, wa_n, wb_n, f_n, ma, mb, mk);
  while (idx < last) {
    __syncthreads();
    const int nqt = (cur.kt + kQuad - 1) / kQuad;

    // y1[a, b, j] = sum_k E[s, a, b, k] Mk[k, k0 + j]: G lanes per (row, quad), along k
    {
      const T* e_s = e_n + static_cast<int64_t>(cur.s) * g.pia * g.pib * g.pik;
      const int rows = cur.ia * cur.ib;
      for (int v = me / G; v < rows * nqt; v += kThreads / G) {
        const int q = v % nqt, row = v / nqt;
        const int a = row / cur.ib, b = row - a * cur.ib;
        const T* er = e_s + (static_cast<int64_t>(a) * g.pib + b) * g.pik;
        const T* mq = mk + q;
        T s0, s1, s2, s3;
        Zero(s0);
        Zero(s1);
        Zero(s2);
        Zero(s3);
        for (int k = gl; k < cur.ik; k += G) {
          const T x = er[k];
          const T* m = mq + k * kp;
          Fma(s0, x, m[0]);
          Fma(s1, x, m[nq]);
          Fma(s2, x, m[2 * nq]);
          Fma(s3, x, m[3 * nq]);
        }
        T* y = y1 + (a * g.pib + b) * rs + q;
        if (G == 1) {
          y[0] = s0;
          y[nq] = s1;
          y[2 * nq] = s2;
          y[3 * nq] = s3;
        } else {
          GroupSum(s0, gmask, G);
          GroupSum(s1, gmask, G);
          GroupSum(s2, gmask, G);
          GroupSum(s3, gmask, G);
          if (G == 2) {
            if (gl == 0) {
              y[0] = s0;
              y[nq] = s1;
            } else {
              y[2 * nq] = s2;
              y[3 * nq] = s3;
            }
          } else if (gl < kQuad) {
            y[gl * nq] = gl == 0 ? s0 : (gl == 1 ? s1 : (gl == 2 ? s2 : s3));
          }
        }
      }
    }
    __syncthreads();

    // y2[A, b, j] = sum_a Ma[a, A] y1[a, b, j], lanes along A
    for (int v = me; v < cur.oa * cur.ib * nqt; v += kThreads) {
      const int A = v % cur.oa, rest = v / cur.oa;
      const int b = rest % cur.ib, q = rest / cur.ib;
      T s0, s1, s2, s3;
      Zero(s0);
      Zero(s1);
      Zero(s2);
      Zero(s3);
      for (int a = 0; a < cur.ia; ++a) {
        const T m = ma[a * g.poa + A];
        const T* y = y1 + (a * g.pib + b) * rs + q;
        Fma(s0, m, y[0]);
        Fma(s1, m, y[nq]);
        Fma(s2, m, y[2 * nq]);
        Fma(s3, m, y[3 * nq]);
      }
      T* z = y2 + A * sa + b * rs + q;
      z[0] = s0;
      z[nq] = s1;
      z[2 * nq] = s2;
      z[3 * nq] = s3;
    }
    __syncthreads();

    Step nxt = cur;
    const int nidx = NextStep(idx + 1, last, ids, in_index, sizes, g, k0, &nxt);
    {
      const T weight = w_n[cur.t];
      T weight1;
      if constexpr (DUAL) {
        weight1 = w_n[g.n_t + cur.t];
      } else {
        Zero(weight1);
      }
      const T* mbb = mb + buf * mb_size;
#pragma unroll
      for (int i = 0; i < QMAX; ++i) {
        const int u = me + i * kThreads;
        int A, q, B;
        Owned(u, nq, g.pob, &A, &q, &B);
        if (u < n_own && A < cur.oa && B < cur.ob && q < nqt) {
          T s0, s1, s2, s3;
          Zero(s0);
          Zero(s1);
          Zero(s2);
          Zero(s3);
          for (int b = 0; b < cur.ib; ++b) {
            const T m = mbb[b * g.pob + B];
            const T* y = y2 + A * sa + b * rs + q;
            Fma(s0, m, y[0]);
            Fma(s1, m, y[nq]);
            Fma(s2, m, y[2 * nq]);
            Fma(s3, m, y[3 * nq]);
          }
          Add(acc[i][0], Mul(weight, s0));
          Add(acc[i][1], Mul(weight, s1));
          Add(acc[i][2], Mul(weight, s2));
          Add(acc[i][3], Mul(weight, s3));
          if constexpr (DUAL) {
            Add(acc1[i][0], Mul(weight1, s0));
            Add(acc1[i][1], Mul(weight1, s1));
            Add(acc1[i][2], Mul(weight1, s2));
            Add(acc1[i][3], Mul(weight1, s3));
          }
        }
      }
    }
    if (nidx < last) LoadStep(nxt, g, k0, nq, kp, wa_n, wb_n, f_n, ma, mb + (buf ^ 1) * mb_size, mk);
    idx = nidx;
    cur = nxt;
    buf ^= 1;
  }

  const int kw = min(Kt, g.pok - k0);
  const int rows = g.poa * g.pob;
  const int64_t block = static_cast<int64_t>(rows) * g.pok;
  __syncthreads();  // every thread is done with y1, y2 and the blocks: the stage reuses them
  StageTile<T, QMAX>(stage, acc, me, n_own, nq, g.pob, rs, kw);
  __syncthreads();
  if constexpr (DUAL) {
    // out (..., 2, n_slots, Poa, Pob, Pok), dots (..., 2, n_slots, n_tiles), R (..., n_slots, Poa, Pob, Pok)
    const T* r = R + orr + slot * block;
    const T sum0 = WriteStaged<T>(stage, out + ((n * 2) * g.n_slots + slot) * block, r, rows, kw, rs, g.pok, k0, me);
    __syncthreads();
    StageTile<T, QMAX>(stage, acc1, me, n_own, nq, g.pob, rs, kw);
    __syncthreads();
    const T sum1 =
        WriteStaged<T>(stage, out + ((n * 2 + 1) * g.n_slots + slot) * block, r, rows, kw, rs, g.pok, k0, me);
    const T total0 = BlockSum(sum0, scratch);
    const T total1 = BlockSum(sum1, scratch);
    if (me == 0) {
      dots[((n * 2) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total0;
      dots[((n * 2 + 1) * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total1;
    }
  } else if (g.mode == 0) {
    WriteStaged<T>(stage, out + (OutputBatch(n, g) * g.n_slots + slot) * block, static_cast<const T*>(nullptr),
                   rows, kw, rs, g.pok, k0, me);
  } else {
    const T* r = R + orr + (slot / g.group) * block;
    const T sum = WriteStaged<T>(stage, static_cast<T*>(nullptr), r, rows, kw, rs, g.pok, k0, me);
    const T total = BlockSum(sum, scratch);
    if (me == 0) out[(n * g.n_slots + slot) * g.n_tiles + blockIdx.y] = total;
  }
}

ffi::Error Invalid(const std::string& what) { return ffi::Error::InvalidArgument("sector_apply: " + what); }

ffi::Error CudaError(cudaError_t error, const std::string& what) {
  return ffi::Error::Internal("sector_apply: " + what + ": " + cudaGetErrorString(error));
}

// A buffer's `rank` leading dimensions against the output's: each of the output's size or 1. Writes the strides of
// the leading dimensions (0 where the size is 1) and returns false on a mismatch.
template <typename Dims>
bool Leading(const Dims& dims, size_t trailing, int rank, const int64_t* out_dims, int64_t* strides) {
  if (dims.size() != trailing + static_cast<size_t>(rank)) return false;
  int64_t stride = 1;
  for (size_t d = rank; d < dims.size(); ++d) stride *= dims[d];
  for (int d = rank - 1; d >= 0; --d) {
    if (dims[d] != 1 && dims[d] != out_dims[d]) return false;
    strides[d] = dims[d] == 1 ? 0 : stride;
    stride *= dims[d];
  }
  return true;
}

// The most dynamic shared memory a block of SiteApply<T> can have: the device's opt-in limit less the kernel's static
// shared memory (the reduction scratch). Asking for the whole opt-in limit fails with cudaErrorInvalidValue (job
// 7460631: TrotSectorApplyInit returned 1).
template <typename T>
int OptInLimit() {
  int device = 0, limit = 48 * 1024;
  if (cudaGetDevice(&device) == cudaSuccess) {
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  }
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, SiteApply<T>) == cudaSuccess) {
    limit -= static_cast<int>(attributes.sharedSizeBytes);
  } else {
    limit -= 1024;
  }
  return limit;
}

int opted_double = 48 * 1024, opted_complex = 48 * 1024;  // dynamic shared memory each instantiation may use

template <typename T>
cudaError_t OptIn(int bytes, int* opted) {
  if (bytes <= *opted) return cudaSuccess;
  const cudaError_t error = cudaFuncSetAttribute(SiteApply<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (error == cudaSuccess) *opted = bytes;
  return error;
}

template <typename T>
ffi::Error Launch(cudaStream_t stream, const ffi::AnyBuffer& e, const ffi::AnyBuffer& wa, const ffi::AnyBuffer& wb,
                  const ffi::AnyBuffer& f, const ffi::AnyBuffer& w, const ffi::AnyBuffer& r,
                  const ffi::AnyBuffer& in_index, const ffi::AnyBuffer& offsets, const ffi::AnyBuffer& ids,
                  const ffi::AnyBuffer& sizes, ffi::AnyBuffer& out, const BatchMap& batch, const Geometry& g,
                  int64_t total, int* opted) {
  const int64_t entries = (static_cast<int64_t>(g.poa) * g.pob + static_cast<int64_t>(g.pia) * g.pib +
                           static_cast<int64_t>(g.poa) * g.pib + g.pik) * g.k_tile +
                          static_cast<int64_t>(g.pia) * g.poa + static_cast<int64_t>(g.pib) * g.pob;
  const int64_t bytes = entries * static_cast<int64_t>(sizeof(T));
  if (bytes > OptInLimit<T>()) {
    return Invalid("a tile needs " + std::to_string(bytes) + " bytes of shared memory: take a smaller k_tile");
  }
  cudaError_t error = OptIn<T>(static_cast<int>(bytes), opted);
  if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit");
  const int64_t blocks = total * g.n_slots;
  if (blocks > 2147483647LL || g.n_tiles > 65535) return Invalid("too many thread blocks for one launch");
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(g.n_tiles));
  SiteApply<T><<<grid, kThreads, static_cast<size_t>(bytes), stream>>>(
      static_cast<const T*>(e.untyped_data()), static_cast<const T*>(wa.untyped_data()),
      static_cast<const T*>(wb.untyped_data()), static_cast<const T*>(f.untyped_data()),
      static_cast<const T*>(w.untyped_data()), static_cast<const T*>(r.untyped_data()),
      static_cast<const int32_t*>(in_index.untyped_data()), static_cast<const int32_t*>(offsets.untyped_data()),
      static_cast<const int32_t*>(ids.untyped_data()), static_cast<const int32_t*>(sizes.untyped_data()), batch, g,
      static_cast<T*>(out.untyped_data()));
  error = cudaGetLastError();
  if (error != cudaSuccess) return CudaError(error, "launching the site kernel");
  return ffi::Error::Success();
}

// The checks and the launch geometry both targets share: fills batch, g and total (the product of the batch
// dimensions); empty is set when there is nothing to compute. out_type and od: the output's (the dual target passes them
// without its field axis); weights_per_t: 2 for the dual target (both fields' weights, (..., 2 T)).
ffi::Error Setup(const ffi::AnyBuffer& e, const ffi::AnyBuffer& wa, const ffi::AnyBuffer& wb, const ffi::AnyBuffer& f,
                 const ffi::AnyBuffer& w, const ffi::AnyBuffer& r, const ffi::AnyBuffer& in_index,
                 const ffi::AnyBuffer& offsets, const ffi::AnyBuffer& ids, const ffi::AnyBuffer& sizes,
                 ffi::DataType out_type, ffi::Span<const int64_t> od, int64_t forward, int64_t k_tile, int64_t mode,
                 int64_t group, int64_t weights_per_t,
                 BatchMap* batch_out, Geometry* g_out, int64_t* total_out, bool* empty) {
  const ffi::DataType type = e.element_type();
  if (type != ffi::DataType::F64 && type != ffi::DataType::C128) return Invalid("E must be float64 or complex128");
  for (ffi::DataType other : {wa.element_type(), wb.element_type(), f.element_type(), w.element_type(),
                              out_type}) {
    if (other != type) return Invalid("E, Wa, Wb, F, the weights and the output must have one dtype");
  }
  if (mode != 0 && mode != 1) return Invalid("mode must be 0 (write) or 1 (dot)");
  if (mode == 1 && r.element_type() != type) return Invalid("R must have E's dtype");
  for (ffi::DataType index : {in_index.element_type(), offsets.element_type(), ids.element_type(),
                              sizes.element_type()}) {
    if (index != ffi::DataType::S32) return Invalid("in_index, offsets, ids and sizes must be int32");
  }
  if (k_tile < 1 || k_tile > 64) return Invalid("k_tile must be in [1, 64]");
  if (group < 1) return Invalid("group must be at least 1");

  const size_t out_trailing = mode == 0 ? 4 : 2;
  if (od.size() < out_trailing || od.size() - out_trailing > static_cast<size_t>(kMaxBatch)) {
    return Invalid("the output has " + std::to_string(od.size()) + " dimensions");
  }
  const int rank = static_cast<int>(od.size() - out_trailing);
  BatchMap batch{};
  batch.rank = rank;
  int64_t total = 1;
  for (int d = 0; d < rank; ++d) {
    batch.dims[d] = od[d];
    total *= od[d];
  }
  const int64_t* out_lead = batch.dims;
  if (!Leading(e.dimensions(), 4, rank, out_lead, batch.e)) return Invalid("E's batch dimensions");
  if (!Leading(wa.dimensions(), 3, rank, out_lead, batch.wa)) return Invalid("Wa's batch dimensions");
  if (!Leading(wb.dimensions(), 3, rank, out_lead, batch.wb)) return Invalid("Wb's batch dimensions");
  if (!Leading(f.dimensions(), 3, rank, out_lead, batch.f)) return Invalid("F's batch dimensions");
  if (!Leading(w.dimensions(), 1, rank, out_lead, batch.w)) return Invalid("the weights' batch dimensions");

  const auto ed = e.dimensions(), wad = wa.dimensions(), wbd = wb.dimensions(), fd = f.dimensions();
  const auto wd = w.dimensions();
  Geometry g{};
  g.n_in = ed[rank];
  g.pia = static_cast<int>(ed[rank + 1]);
  g.pib = static_cast<int>(ed[rank + 2]);
  g.pik = static_cast<int>(ed[rank + 3]);
  g.n_t = wad[rank];
  g.ra = static_cast<int>(wad[rank + 1]);
  g.ca = static_cast<int>(wad[rank + 2]);
  g.rb = static_cast<int>(wbd[rank + 1]);
  g.cb = static_cast<int>(wbd[rank + 2]);
  g.rk = static_cast<int>(fd[rank + 1]);
  g.ck = static_cast<int>(fd[rank + 2]);
  if (wbd[rank] != g.n_t || fd[rank] != g.n_t || wd[rank] != weights_per_t * g.n_t) {
    return Invalid("Wa, Wb, F and the weights differ in their number of transitions");
  }
  g.n_slots = od[rank];
  if (mode == 0) {
    g.poa = static_cast<int>(od[rank + 1]);
    g.pob = static_cast<int>(od[rank + 2]);
    g.pok = static_cast<int>(od[rank + 3]);
  } else {
    if (!Leading(r.dimensions(), 4, rank, out_lead, batch.r)) return Invalid("R's batch dimensions");
    const auto rd = r.dimensions();
    g.poa = static_cast<int>(rd[rank + 1]);
    g.pob = static_cast<int>(rd[rank + 2]);
    g.pok = static_cast<int>(rd[rank + 3]);
    if (g.n_slots != rd[rank] * group) return Invalid("the slots are not R's labels times group");
  }
  g.forward = forward != 0 ? 1 : 0;
  g.k_tile = static_cast<int>(k_tile);
  g.mode = static_cast<int>(mode);
  g.group = static_cast<int>(group);
  g.n_tiles = g.pok > 0 ? static_cast<int>((g.pok + k_tile - 1) / k_tile) : 0;
  if (mode == 1 && od[rank + 1] != g.n_tiles) return Invalid("the dot output's last dimension is not the K tiles");
  const bool spans = g.forward ? (g.ra == g.pia && g.rb == g.pib && g.rk == g.pik && g.ca == g.poa &&
                                  g.cb == g.pob && g.ck == g.pok)
                               : (g.ca == g.pia && g.cb == g.pib && g.ck == g.pik && g.ra == g.poa &&
                                  g.rb == g.pob && g.rk == g.pok);
  if (!spans) return Invalid("the blocks' shapes are not the environments' (a uniform layout's SitePlan)");
  if (static_cast<int64_t>(in_index.element_count()) != g.n_t ||
      static_cast<int64_t>(ids.element_count()) != g.n_t ||
      static_cast<int64_t>(sizes.element_count()) != 6 * g.n_t ||
      static_cast<int64_t>(offsets.element_count()) != g.n_slots + 1) {
    return Invalid("in_index, ids, sizes or offsets do not match the transitions and slots");
  }
  *batch_out = batch;
  *g_out = g;
  *total_out = total;
  *empty = total == 0 || g.n_slots == 0 || g.pok == 0 || g.poa == 0 || g.pob == 0;
  return ffi::Error::Success();
}

ffi::Error SiteApplyImpl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                         ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                         ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                         ffi::Result<ffi::AnyBuffer> out, int64_t forward, int64_t k_tile, int64_t mode,
                         int64_t group) {
  BatchMap batch{};
  Geometry g{};
  int64_t total = 0;
  bool empty = false;
  ffi::Error status = Setup(e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->element_type(), out->dimensions(),
                            forward, k_tile, mode, group, 1,
                            &batch, &g, &total, &empty);
  if (status.failure() || empty) return status;
  if (e.element_type() == ffi::DataType::C128) {
    return Launch<Complex>(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, *out, batch, g, total,
                           &opted_complex);
  }
  return Launch<double>(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, *out, batch, g, total,
                        &opted_double);
}

// ---- variant 2 ----

template <typename Kernel>
int OptInLimitOf(Kernel kernel) {
  int device = 0, limit = 48 * 1024;
  if (cudaGetDevice(&device) == cudaSuccess) {
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  }
  cudaFuncAttributes attributes{};
  limit -= cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess ? static_cast<int>(attributes.sharedSizeBytes)
                                                                       : 1024;
  return limit;
}

// dynamic shared memory each SiteApply2 / SiteApply3 / SiteApply5 instantiation may use: [variant 2, 3, 4, 5][complex]
// [QMAX (variant 5: UMAX) 1, 2, 4, 8][MINB 2, 3][DUAL]
int opted2[4][2][4][2][2];
bool opted2_set = false;

int* Opted2(int variant, bool complex_, int qmax, int min_blocks, bool dual) {
  if (!opted2_set) {
    for (auto& a : opted2)
      for (auto& b : a)
        for (auto& c : b)
          for (auto& d : c)
            for (int& x : d) x = 48 * 1024;
    opted2_set = true;
  }
  const int v = variant == 3 ? 1 : (variant == 4 ? 2 : (variant == 5 ? 3 : 0));
  const int q = qmax == 1 ? 0 : (qmax == 2 ? 1 : (qmax == 4 ? 2 : 3));
  return &opted2[v][complex_ ? 1 : 0][q][min_blocks == 3 ? 1 : 0][dual ? 1 : 0];
}

template <typename T>
using Kernel2 = void (*)(const T*, const T*, const T*, const T*, const T*, const T*, const int32_t*, const int32_t*,
                         const int32_t*, const int32_t*, BatchMap, Geometry, T*, T*);

// SiteApply2 (MMA false: variant 2; true: variant 4) for qmax, min_blocks and dual, or nullptr.
template <typename T, bool MMA>
Kernel2<T> SiteApply2Pick(int qmax, int min_blocks, bool dual) {
  if (dual) {
    if (min_blocks != 2) return nullptr;
    switch (qmax) {
      case 1:
        return SiteApply2<T, 1, 2, true, MMA>;
      case 2:
        return SiteApply2<T, 2, 2, true, MMA>;
      default:
        return nullptr;
    }
  }
  if (min_blocks == 2) {
    switch (qmax) {
      case 1:
        return SiteApply2<T, 1, 2, false, MMA>;
      case 2:
        return SiteApply2<T, 2, 2, false, MMA>;
      case 4:
        return SiteApply2<T, 4, 2, false, MMA>;
      default:
        return nullptr;
    }
  }
  if (min_blocks == 3) {
    switch (qmax) {
      case 1:
        return SiteApply2<T, 1, 3, false, MMA>;
      case 2:
        return SiteApply2<T, 2, 3, false, MMA>;
      default:
        return nullptr;  // four quads per thread do not fit 80 registers
    }
  }
  return nullptr;
}

// SiteApply5 for umax units per warp (1, 2, 4 or 8; dual 1, 2 or 4) at two blocks per SM, or nullptr.
template <typename T>
Kernel2<T> SiteApply5Pick(int umax, int min_blocks, bool dual) {
  if (min_blocks != 2) return nullptr;
  if (dual) {
    switch (umax) {
      case 1:
        return SiteApply5<T, 1, true>;
      case 2:
        return SiteApply5<T, 2, true>;
      case 4:
        return SiteApply5<T, 4, true>;
      default:
        return nullptr;
    }
  }
  switch (umax) {
    case 1:
      return SiteApply5<T, 1, false>;
    case 2:
      return SiteApply5<T, 2, false>;
    case 4:
      return SiteApply5<T, 4, false>;
    case 8:
      return SiteApply5<T, 8, false>;
    default:
      return nullptr;
  }
}

// The instantiation for qmax quads per thread and min_blocks resident blocks per SM (__launch_bounds__: at 3 the
// compiler keeps to 80 registers and spilled 56-152 bytes per thread in the complex kernels, job 7464991; at 2, 128),
// dual (the field sweep's two fields in one launch: qmax 1 or 2, min_blocks 2) and the variant (3: SiteApply3, two
// blocks per SM only; 4: SiteApply2 with the trial leg on the tensor cores, as variant 2 otherwise; 5: SiteApply5, qmax
// the MMA units per warp).
template <typename T>
Kernel2<T> SiteApply2Of(int qmax, int min_blocks, bool dual = false, int variant = 2) {
  if (variant == 5) return SiteApply5Pick<T>(qmax, min_blocks, dual);
  if (variant == 4) return SiteApply2Pick<T, true>(qmax, min_blocks, dual);
  if (variant == 3) {
    if (min_blocks != 2) return nullptr;
    if (dual) {
      return qmax == 1 ? SiteApply3<T, 1, true> : (qmax == 2 ? SiteApply3<T, 2, true> : nullptr);
    }
    switch (qmax) {
      case 1:
        return SiteApply3<T, 1, false>;
      case 2:
        return SiteApply3<T, 2, false>;
      case 4:
        return SiteApply3<T, 4, false>;
      default:
        return nullptr;
    }
  }
  return SiteApply2Pick<T, false>(qmax, min_blocks, dual);
}

template <typename T>
cudaError_t OptIn2(int qmax, int min_blocks, bool dual, int bytes, int variant = 2) {
  int* opted = Opted2(variant, sizeof(T) == sizeof(Complex), qmax, min_blocks, dual);
  if (bytes <= *opted) return cudaSuccess;
  const cudaError_t error = cudaFuncSetAttribute(SiteApply2Of<T>(qmax, min_blocks, dual, variant),
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (error == cudaSuccess) *opted = bytes;
  return error;
}

// Shared memory (entries) of a tile of variant 2, 3, 4 or 5 (sector_kernel.k_tile2 / 3 / 4 / 5 keep it within the
// budget; variant 5's strides depend on the dtype).
int64_t TileEntries(const Geometry& g, int variant, bool complex_) {
  if (variant == 5) {
    const Strides5 s = Strides5Of(g, complex_);
    const int64_t entries = static_cast<int64_t>(g.pia) * s.sa1 + static_cast<int64_t>(g.poa) * s.sa2 +
                            static_cast<int64_t>(g.pik) * s.smk + static_cast<int64_t>(g.pia) * s.sma +
                            2 * static_cast<int64_t>(g.pib) * s.smb;
    const int64_t stage = static_cast<int64_t>(g.poa) * g.pob * (g.k_tile + 1);
    return entries > stage ? entries : stage;
  }
  const int64_t nq = (g.k_tile + kQuad - 1) / kQuad, kp = kQuad * nq;
  const int64_t blocks = static_cast<int64_t>(g.pia) * g.poa + 2 * static_cast<int64_t>(g.pib) * g.pob;
  if (variant != 3) {
    const int64_t entries =
        (static_cast<int64_t>(g.pia) * g.pib + static_cast<int64_t>(g.poa) * g.pib + g.pik) * kp + blocks;
    if (variant != 4) return entries;
    const int64_t stage = static_cast<int64_t>(g.poa) * g.pob * (kp + 1);  // variant 4's output stage
    return entries > stage ? entries : stage;
  }
  const int64_t rs = RowStride3(static_cast<int>(kp)), sa = AlphaStride3(g.pib, static_cast<int>(rs));
  const int64_t entries = static_cast<int64_t>(g.pia) * g.pib * rs + g.poa * sa + g.pik * kp + blocks;
  const int64_t stage = static_cast<int64_t>(g.poa) * g.pob * rs;
  return entries > stage ? entries : stage;
}

template <typename T>
ffi::Error Launch2(cudaStream_t stream, const ffi::AnyBuffer& e, const ffi::AnyBuffer& wa, const ffi::AnyBuffer& wb,
                   const ffi::AnyBuffer& f, const ffi::AnyBuffer& w, const ffi::AnyBuffer& r,
                   const ffi::AnyBuffer& in_index, const ffi::AnyBuffer& offsets, const ffi::AnyBuffer& ids,
                   const ffi::AnyBuffer& sizes, void* out, void* dots, const BatchMap& batch, const Geometry& g_in,
                   int64_t total, int qmax, int min_blocks, bool dual, int variant = 2, int64_t e_offset = 0) {
  const Kernel2<T> kernel = SiteApply2Of<T>(qmax, min_blocks, dual, variant);
  if (kernel == nullptr) {
    return Invalid("(qmax, min_blocks) must be (1, 2 or 4; 2) or (1 or 2; 3), (1 or 2; 2) for the dual targets, and "
                   "min_blocks 2 for variant 3; variant 5: qmax (units per warp) 1, 2, 4 or 8 (dual 1, 2 or 4), "
                   "min_blocks 2");
  }
  Geometry g = g_in;
  const int64_t nq = (g.k_tile + kQuad - 1) / kQuad;
  g.lanes_k = nq == 1 ? 4 : (nq == 2 ? 2 : 1);
  if (variant == 5) {
    const int64_t units = ((g.pob + 7) / 8) * ((static_cast<int64_t>(g.poa) * g.k_tile + 7) / 8);
    if (units > static_cast<int64_t>(qmax) * kWarps) {
      return Invalid("the tile has more 8 x 8 units than qmax x " + std::to_string(kWarps) +
                     " (variant 5): take a smaller k_tile");
    }
  } else if (static_cast<int64_t>(g.poa) * nq * g.pob > static_cast<int64_t>(qmax) * kThreads) {
    return Invalid("the tile has more quads than qmax x " + std::to_string(kThreads) + ": take a smaller k_tile");
  }
  const int64_t bytes = TileEntries(g, variant, sizeof(T) == sizeof(Complex)) * static_cast<int64_t>(sizeof(T));
  if (bytes > OptInLimitOf(kernel)) {
    return Invalid("a tile needs " + std::to_string(bytes) + " bytes of shared memory: take a smaller k_tile");
  }
  cudaError_t error = OptIn2<T>(qmax, min_blocks, dual, static_cast<int>(bytes), variant);
  if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit");
  const int64_t blocks = total * g.n_slots;
  if (blocks > 2147483647LL || g.n_tiles > 65535) return Invalid("too many thread blocks for one launch");
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(g.n_tiles));
  const T* input = static_cast<const T*>(e.untyped_data());
  if (e_offset != 0) input += e_offset;
  kernel<<<grid, kThreads, static_cast<size_t>(bytes), stream>>>(
      input, static_cast<const T*>(wa.untyped_data()), static_cast<const T*>(wb.untyped_data()),
      static_cast<const T*>(f.untyped_data()),
      static_cast<const T*>(w.untyped_data()), static_cast<const T*>(r.untyped_data()),
      static_cast<const int32_t*>(in_index.untyped_data()), static_cast<const int32_t*>(offsets.untyped_data()),
      static_cast<const int32_t*>(ids.untyped_data()), static_cast<const int32_t*>(sizes.untyped_data()), batch, g,
      static_cast<T*>(out), static_cast<T*>(dots));
  error = cudaGetLastError();
  if (error != cudaSuccess) return CudaError(error, "launching the site kernel (variant " + std::to_string(variant) + ")");
  return ffi::Error::Success();
}

ffi::Error SiteApplyCommon(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                           ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                           ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                           ffi::Result<ffi::AnyBuffer> out, int64_t forward, int64_t k_tile, int64_t mode,
                           int64_t group, int64_t qmax, int64_t min_blocks, int variant) {
  BatchMap batch{};
  Geometry g{};
  int64_t total = 0;
  bool empty = false;
  ffi::Error status = Setup(e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->element_type(), out->dimensions(),
                            forward, k_tile, mode, group, 1, &batch, &g, &total, &empty);
  if (status.failure() || empty) return status;
  if (e.element_type() == ffi::DataType::C128) {
    return Launch2<Complex>(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->untyped_data(), nullptr,
                            batch, g, total, static_cast<int>(qmax), static_cast<int>(min_blocks), false, variant);
  }
  return Launch2<double>(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->untyped_data(), nullptr,
                         batch, g, total, static_cast<int>(qmax), static_cast<int>(min_blocks), false, variant);
}

ffi::Error SiteApply2Impl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                          ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                          ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                          ffi::Result<ffi::AnyBuffer> out, int64_t forward, int64_t k_tile, int64_t mode,
                          int64_t group, int64_t qmax, int64_t min_blocks) {
  return SiteApplyCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, forward, k_tile, mode, group,
                         qmax, min_blocks, 2);
}

ffi::Error SiteApply3Impl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                          ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                          ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                          ffi::Result<ffi::AnyBuffer> out, int64_t forward, int64_t k_tile, int64_t mode,
                          int64_t group, int64_t qmax, int64_t min_blocks) {
  return SiteApplyCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, forward, k_tile, mode, group,
                         qmax, min_blocks, 3);
}

ffi::Error SiteApply4Impl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                          ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                          ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                          ffi::Result<ffi::AnyBuffer> out, int64_t forward, int64_t k_tile, int64_t mode,
                          int64_t group, int64_t qmax, int64_t min_blocks) {
  return SiteApplyCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, forward, k_tile, mode, group,
                         qmax, min_blocks, 4);
}

ffi::Error SiteApply5Impl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                          ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                          ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                          ffi::Result<ffi::AnyBuffer> out, int64_t forward, int64_t k_tile, int64_t mode,
                          int64_t group, int64_t qmax, int64_t min_blocks) {
  return SiteApplyCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, forward, k_tile, mode, group,
                         qmax, min_blocks, 5);
}

// A forward shift and an opening write disjoint members of (..., survivors + 1, slots, Pa, Pb, Pt). Keep the
// original input strides in the shift's BatchMap so expired members can be skipped without copying the suffix.
ffi::Error SiteApplyStackImpl(cudaStream_t stream, ffi::AnyBuffer stack, ffi::AnyBuffer ma, ffi::AnyBuffer mb,
                              ffi::AnyBuffer mf, ffi::AnyBuffer mw, ffi::AnyBuffer mi, ffi::AnyBuffer mo,
                              ffi::AnyBuffer mt, ffi::AnyBuffer ms, ffi::AnyBuffer left, ffi::AnyBuffer oa,
                              ffi::AnyBuffer ob, ffi::AnyBuffer of, ffi::AnyBuffer ow, ffi::AnyBuffer oi,
                              ffi::AnyBuffer oo, ffi::AnyBuffer ot, ffi::AnyBuffer os, ffi::Result<ffi::AnyBuffer> out,
                              int64_t first, int64_t move_k_tile, int64_t move_qmax, int64_t move_min_blocks,
                              int64_t move_variant, int64_t open_k_tile, int64_t open_qmax, int64_t open_min_blocks,
                              int64_t open_variant) {
  const auto od = out->dimensions(), sd = stack.dimensions();
  if (od.size() < 5 || od.size() > kMaxBatch + 4 || sd.size() != od.size()) {
    return Invalid("the stack and output must have one member axis before the four environment axes");
  }
  const size_t member_axis = od.size() - 5;
  const int64_t members = sd[member_axis];
  if (first < 0 || first >= members || od[member_axis] != members - first + 1) {
    return Invalid("the stack must have a surviving suffix and the output must have room for one opening");
  }
  const int64_t kept = members - first;
  const auto step = [&](bool opening, const ffi::AnyBuffer& e, const ffi::AnyBuffer& wa, const ffi::AnyBuffer& wb,
                        const ffi::AnyBuffer& f, const ffi::AnyBuffer& w, const ffi::AnyBuffer& in_index,
                        const ffi::AnyBuffer& offsets, const ffi::AnyBuffer& ids, const ffi::AnyBuffer& sizes,
                        int64_t k_tile, int qmax, int min_blocks, int variant) -> ffi::Error {
    int64_t dims[kMaxBatch + 4];
    size_t ndim = 0;
    for (size_t axis = 0; axis < od.size(); ++axis) {
      if (axis == member_axis) {
        if (!opening) dims[ndim++] = members;
      } else {
        dims[ndim++] = od[axis];
      }
    }
    BatchMap batch{};
    Geometry g{};
    int64_t total = 0;
    bool empty = false;
    ffi::Error status = Setup(e, wa, wb, f, w, e, in_index, offsets, ids, sizes, out->element_type(),
                              ffi::Span<const int64_t>(dims, ndim), 1, k_tile, 0, 1, 1, &batch, &g, &total, &empty);
    if (status.failure() || empty) return status;
    g.stack_members = kept + 1;
    g.stack_opening = opening;
    int64_t e_offset = 0;
    if (!opening) {
      batch.dims[member_axis] = kept;
      total = total / members * kept;
      e_offset = first * batch.e[member_axis];
    }
    if (e.element_type() == ffi::DataType::C128) {
      return Launch2<Complex>(stream, e, wa, wb, f, w, e, in_index, offsets, ids, sizes, out->untyped_data(),
                              nullptr, batch, g, total, qmax, min_blocks, false, variant, e_offset);
    }
    return Launch2<double>(stream, e, wa, wb, f, w, e, in_index, offsets, ids, sizes, out->untyped_data(),
                           nullptr, batch, g, total, qmax, min_blocks, false, variant, e_offset);
  };
  ffi::Error status = step(false, stack, ma, mb, mf, mw, mi, mo, mt, ms,
                           move_k_tile, move_qmax, move_min_blocks, move_variant);
  if (status.failure()) return status;
  return step(true, left, oa, ob, of, ow, oi, oo, ot, os, open_k_tile, open_qmax, open_min_blocks, open_variant);
}

// The field sweep's site in one launch (TROT_FIELD_FUSED): the forward write step with both fields' weights (weights
// (..., 2 T): sign x diagonal[0][physical], then sign x diagonal[1][physical]) into out (..., 2, n_slots, Poa, Pob,
// Pok), and each field's tiles against R (..., n_slots, Poa, Pob, Pok) into dots (..., 2, n_slots, n_tiles).
ffi::Error SiteApplyDualCommon(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                               ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                               ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                               ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> dots, int64_t k_tile,
                               int64_t qmax, int64_t min_blocks, int variant) {
  const auto full = out->dimensions();
  if (full.size() < 5) return Invalid("the dual output must be (..., 2, n_slots, Poa, Pob, Pok)");
  const size_t rank = full.size() - 5;
  if (full[rank] != 2) return Invalid("the dual output's field axis must have 2 entries");
  std::vector<int64_t> od(full.begin(), full.end());
  od.erase(od.begin() + static_cast<std::ptrdiff_t>(rank));  // the write step's (..., n_slots, Poa, Pob, Pok)
  BatchMap batch{};
  Geometry g{};
  int64_t total = 0;
  bool empty = false;
  ffi::Error status = Setup(e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->element_type(),
                            ffi::Span<const int64_t>(od.data(), od.size()), 1, k_tile, 0, 1, 2, &batch, &g, &total,
                            &empty);
  if (status.failure()) return status;
  if (r.element_type() != e.element_type() || dots->element_type() != e.element_type()) {
    return Invalid("R and dots must have E's dtype");
  }
  if (!Leading(r.dimensions(), 4, static_cast<int>(rank), batch.dims, batch.r)) return Invalid("R's batch dimensions");
  const auto rd = r.dimensions(), dd = dots->dimensions();
  if (rd[rank] != g.n_slots || rd[rank + 1] != g.poa || rd[rank + 2] != g.pob || rd[rank + 3] != g.pok) {
    return Invalid("R must be (..., n_slots, Poa, Pob, Pok) of the output");
  }
  if (dd.size() != rank + 3 || dd[rank] != 2 || dd[rank + 1] != g.n_slots || dd[rank + 2] != g.n_tiles) {
    return Invalid("dots must be (..., 2, n_slots, n_tiles)");
  }
  for (size_t d = 0; d < rank; ++d) {
    if (dd[d] != full[d]) return Invalid("dots' batch dimensions differ from the output's");
  }
  if (empty) return ffi::Error::Success();
  if (e.element_type() == ffi::DataType::C128) {
    return Launch2<Complex>(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->untyped_data(),
                            dots->untyped_data(), batch, g, total, static_cast<int>(qmax),
                            static_cast<int>(min_blocks), true, variant);
  }
  return Launch2<double>(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out->untyped_data(),
                         dots->untyped_data(), batch, g, total, static_cast<int>(qmax), static_cast<int>(min_blocks),
                         true, variant);
}

ffi::Error SiteApply2DualImpl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                              ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                              ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                              ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> dots, int64_t k_tile,
                              int64_t qmax, int64_t min_blocks) {
  return SiteApplyDualCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, dots, k_tile, qmax,
                             min_blocks, 2);
}

ffi::Error SiteApply3DualImpl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                              ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                              ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                              ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> dots, int64_t k_tile,
                              int64_t qmax, int64_t min_blocks) {
  return SiteApplyDualCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, dots, k_tile, qmax,
                             min_blocks, 3);
}

ffi::Error SiteApply4DualImpl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                              ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                              ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                              ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> dots, int64_t k_tile,
                              int64_t qmax, int64_t min_blocks) {
  return SiteApplyDualCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, dots, k_tile, qmax,
                             min_blocks, 4);
}

ffi::Error SiteApply5DualImpl(cudaStream_t stream, ffi::AnyBuffer e, ffi::AnyBuffer wa, ffi::AnyBuffer wb,
                              ffi::AnyBuffer f, ffi::AnyBuffer w, ffi::AnyBuffer r, ffi::AnyBuffer in_index,
                              ffi::AnyBuffer offsets, ffi::AnyBuffer ids, ffi::AnyBuffer sizes,
                              ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> dots, int64_t k_tile,
                              int64_t qmax, int64_t min_blocks) {
  return SiteApplyDualCommon(stream, e, wa, wb, f, w, r, in_index, offsets, ids, sizes, out, dots, k_tile, qmax,
                             min_blocks, 5);
}

template <typename T>
cudaError_t InitVariant2() {
  for (int variant : {2, 3, 4, 5}) {
    for (int dual = 0; dual < 2; ++dual) {
      for (int min_blocks : {2, 3}) {
        for (int qmax : {1, 2, 4, 8}) {
          const Kernel2<T> kernel = SiteApply2Of<T>(qmax, min_blocks, dual != 0, variant);
          if (kernel == nullptr) continue;
          const cudaError_t error = OptIn2<T>(qmax, min_blocks, dual != 0, OptInLimitOf(kernel), variant);
          if (error != cudaSuccess) return error;
        }
      }
    }
  }
  return cudaSuccess;
}

}  // namespace

// Called once from Python (sector_kernel._register) before any jit: lets every instantiation (both variants) use the
// device's whole opt-in shared memory, outside any CUDA graph capture. Returns 0 or the CUDA error code.
extern "C" int TrotSectorApplyInit() {
  cudaError_t error = OptIn<double>(OptInLimit<double>(), &opted_double);
  if (error != cudaSuccess) return static_cast<int>(error);
  error = OptIn<Complex>(OptInLimit<Complex>(), &opted_complex);
  if (error != cudaSuccess) return static_cast<int>(error);
  error = InitVariant2<double>();
  if (error != cudaSuccess) return static_cast<int>(error);
  return static_cast<int>(InitVariant2<Complex>());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply, SiteApplyImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out
                                  .Attr<int64_t>("forward")
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("mode")
                                  .Attr<int64_t>("group"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 2: the same inputs, outputs and attributes, qmax (1, 2 or 4: quads each thread owns; the tile's
// Poa x ceil(k_tile / 4) x Pob quads must fit qmax x 256) and min_blocks (2, or 3 with qmax 1 or 2).
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply2, SiteApply2Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out
                                  .Attr<int64_t>("forward")
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("mode")
                                  .Attr<int64_t>("group")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApplyStack, SiteApplyStackImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // stack
                                  .Arg<ffi::AnyBuffer>()  // shift Wa
                                  .Arg<ffi::AnyBuffer>()  // shift Wb
                                  .Arg<ffi::AnyBuffer>()  // shift F
                                  .Arg<ffi::AnyBuffer>()  // shift weights
                                  .Arg<ffi::AnyBuffer>()  // shift in_index
                                  .Arg<ffi::AnyBuffer>()  // shift offsets
                                  .Arg<ffi::AnyBuffer>()  // shift ids
                                  .Arg<ffi::AnyBuffer>()  // shift sizes
                                  .Arg<ffi::AnyBuffer>()  // left environment
                                  .Arg<ffi::AnyBuffer>()  // opening Wa
                                  .Arg<ffi::AnyBuffer>()  // opening Wb
                                  .Arg<ffi::AnyBuffer>()  // opening F
                                  .Arg<ffi::AnyBuffer>()  // opening weights
                                  .Arg<ffi::AnyBuffer>()  // opening in_index
                                  .Arg<ffi::AnyBuffer>()  // opening offsets
                                  .Arg<ffi::AnyBuffer>()  // opening ids
                                  .Arg<ffi::AnyBuffer>()  // opening sizes
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("first")
                                  .Attr<int64_t>("move_k_tile")
                                  .Attr<int64_t>("move_qmax")
                                  .Attr<int64_t>("move_min_blocks")
                                  .Attr<int64_t>("move_variant")
                                  .Attr<int64_t>("open_k_tile")
                                  .Attr<int64_t>("open_qmax")
                                  .Attr<int64_t>("open_min_blocks")
                                  .Attr<int64_t>("open_variant"),
                              {ffi::Traits::kCmdBufferCompatible});

// The field sweep's site in one launch (TROT_FIELD_FUSED, sector_kernel.site_apply_dual): variant 2 with both fields'
// weights (..., 2 T) and two outputs, the environments (..., 2, n_slots, Poa, Pob, Pok) and the tiles' dot products
// with R (..., 2, n_slots, n_tiles). Forward only.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply2Dual, SiteApply2DualImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights (..., 2 T)
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out (..., 2, n_slots, Poa, Pob, Pok)
                                  .Ret<ffi::AnyBuffer>()  // dots (..., 2, n_slots, n_tiles)
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 3 (TROT_SECTOR_KERNEL_VARIANT=3, 2026-11-16, SiteApply3): the same inputs, outputs and attributes as
// TrotSectorApply2 and TrotSectorApply2Dual (min_blocks must be 2).
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply3, SiteApply3Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out
                                  .Attr<int64_t>("forward")
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("mode")
                                  .Attr<int64_t>("group")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply3Dual, SiteApply3DualImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights (..., 2 T)
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out (..., 2, n_slots, Poa, Pob, Pok)
                                  .Ret<ffi::AnyBuffer>()  // dots (..., 2, n_slots, n_tiles)
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 4 (TROT_SECTOR_KERNEL_VARIANT=4, 2026-11-17, SiteApply2 with MMA: the trial leg on the FP64 tensor cores):
// the same inputs, outputs and attributes as TrotSectorApply2 and TrotSectorApply2Dual.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply4, SiteApply4Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out
                                  .Attr<int64_t>("forward")
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("mode")
                                  .Attr<int64_t>("group")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply4Dual, SiteApply4DualImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights (..., 2 T)
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out (..., 2, n_slots, Poa, Pob, Pok)
                                  .Ret<ffi::AnyBuffer>()  // dots (..., 2, n_slots, n_tiles)
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 5 (TROT_SECTOR_KERNEL_VARIANT=5, 2026-11-17, SiteApply5: all three legs on the FP64 tensor cores): the same
// inputs, outputs and attributes as TrotSectorApply2 and TrotSectorApply2Dual, qmax the 8 x 8 output units each warp
// keeps (1, 2, 4 or 8; dual 1, 2 or 4: ceil(Pob / 8) x ceil(Poa k_tile / 8) must fit qmax x 8), min_blocks 2.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply5, SiteApply5Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out
                                  .Attr<int64_t>("forward")
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("mode")
                                  .Attr<int64_t>("group")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorApply5Dual, SiteApply5DualImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // E
                                  .Arg<ffi::AnyBuffer>()  // Wa
                                  .Arg<ffi::AnyBuffer>()  // Wb
                                  .Arg<ffi::AnyBuffer>()  // F
                                  .Arg<ffi::AnyBuffer>()  // weights (..., 2 T)
                                  .Arg<ffi::AnyBuffer>()  // R
                                  .Arg<ffi::AnyBuffer>()  // in_index
                                  .Arg<ffi::AnyBuffer>()  // offsets
                                  .Arg<ffi::AnyBuffer>()  // ids
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // out (..., 2, n_slots, Poa, Pob, Pok)
                                  .Ret<ffi::AnyBuffer>()  // dots (..., 2, n_slots, n_tiles)
                                  .Attr<int64_t>("k_tile")
                                  .Attr<int64_t>("qmax")
                                  .Attr<int64_t>("min_blocks"),
                              {ffi::Traits::kCmdBufferCompatible});
