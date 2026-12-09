// One factorisation M = Q R of the walker-to-MPS conversion (trot.gmps.engine.factor_sectors) in one kernel launch, on
// every sector's exact size: an XLA FFI custom call (trot.gmps.factor_kernel, TROT_FACTOR_KERNEL=1).
//
// The conversion runs ~2200 factorisations per walker conversion on YC3x40 (walker bond 16), each sector at most
// 10 x 10. The first version gave every (walker, sector) a thread block of 128 threads and synchronised the block at
// every Jacobi rotation step and Householder reflector: 118 us per op at walker bond 16 and 419 us at the
// measurement's bond 64 (job 7462416: 79% and 95% of the conversions' GPU time), no faster than cuSOLVER's batched
// calls. Now a sector of at most WARP_MAX_DIM rows and columns is one warp's work (several sectors per thread block,
// warp-synchronous: __syncwarp only), and only larger sectors take a whole thread block, with the same algorithm.
//
// Inputs (row-major; any leading batch dimensions on M, none or ones on the tables):
//   M        (..., spins, n_rows, n_cols)  float64 or complex128
//   jobs     (n_jobs, 8) int32   per sector: channel, kind, nr, nc, rank, offset, start of its rows in `index`, unused;
//                                kind (engine.SECTOR_KINDS): 0 row1, 1 col1, 2 qr (exact), 3 eigh_rows, 4 eigh_cols
//   index    (sum of nr + nc,) int32  each sector's rows of M, then its columns
// Attributes: max_dim (the largest nr or nc of the op), max_sweeps (Jacobi), tol (Jacobi rotation threshold: rotate
//   while |G_pq| > tol sqrt(|G_pp G_qq|) and |G_pq| > tol trace(G); 0: 1e-15), warp_max_dim (sectors up to this size go to warps; the
//   op's largest decides for the whole op), warps_per_block.
// Outputs: Q (..., spins, n_rows, K), R (..., spins, K, n_cols): for a sector with rows r, columns c, rank k and offset o,
//   Q[r, o:o+k] and R[o:o+k, c] are its factors (row1: Q = 1, R = B; col1: Q = B/|B|, R = |B|; qr: the reduced QR,
//   first k columns / rows; eigh_rows: Q = the top-k eigenvectors V of B B^H, R = V^H B; eigh_cols: with V those of
//   B^H B and s = sqrt(their eigenvalues), Q = B V / s, R = s V^H), the same factors as factor_sectors' up to the
//   phase of each column (a gauge of the bond, which the MPS's contractions do not see). Zero elsewhere.
//
// Per sector, in shared memory: D^2 for the sector (B), D^2 for the Gram matrix or the QR's reflectors, D^2 for the
// eigenvectors or Q, 2 D scalars, 2 D doubles, D ints (D = max_dim). No host synchronisation, no allocation:
// command-buffer compatible.
//
// A second target, TrotFactorOp2 (TROT_FACTOR_KERNEL_VARIANT=2, 2026-11-13), is the same op with JacobiFused: each
// round's rotations applied in one pass of 2 x 2 blocks. A third, TrotFactorOp3 (TROT_FACTOR_KERNEL_VARIANT=3, 2026-11-16),
// gives the sectors that fit a warp teams of 8, 16 or 32 lanes (FactorTeams), several sectors per warp.
//
// A fourth target, TrotGivensAngles (TROT_ANGLES_KERNEL=1, 2026-11-20), is not a factorisation: the Givens angles that
// start the conversion (engine.device_channel_angles), every window of a walker in one warp (see GivensAngles below).
//
// Build: build.sh (nvcc, the FFI headers of the installed jaxlib), into libtrot_factor_op.so.

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kBlockThreads = 128;
constexpr int kBlockWarps = kBlockThreads / 32;

struct Complex {
  double re, im;
};

__device__ __forceinline__ void Zero(double& x) { x = 0.0; }
__device__ __forceinline__ void Zero(Complex& x) { x.re = 0.0; x.im = 0.0; }
__device__ __forceinline__ double One(double) { return 1.0; }
__device__ __forceinline__ Complex One(Complex) { return Complex{1.0, 0.0}; }
__device__ __forceinline__ double Conj(double x) { return x; }
__device__ __forceinline__ Complex Conj(Complex x) { return Complex{x.re, -x.im}; }
__device__ __forceinline__ double Abs2(double x) { return x * x; }
__device__ __forceinline__ double Abs2(Complex x) { return x.re * x.re + x.im * x.im; }
__device__ __forceinline__ double Real(double x) { return x; }
__device__ __forceinline__ double Real(Complex x) { return x.re; }
__device__ __forceinline__ double Mul(double a, double b) { return a * b; }
__device__ __forceinline__ Complex Mul(Complex a, Complex b) {
  return Complex{a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
__device__ __forceinline__ double Scale(double a, double s) { return a * s; }
__device__ __forceinline__ Complex Scale(Complex a, double s) { return Complex{a.re * s, a.im * s}; }
__device__ __forceinline__ double Sub(double a, double b) { return a - b; }
__device__ __forceinline__ Complex Sub(Complex a, Complex b) { return Complex{a.re - b.re, a.im - b.im}; }
__device__ __forceinline__ double Add(double a, double b) { return a + b; }
__device__ __forceinline__ Complex Add(Complex a, Complex b) { return Complex{a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ void Fma(double& acc, double a, double b) { acc = fma(a, b, acc); }
__device__ __forceinline__ void Fma(Complex& acc, Complex a, Complex b) {
  acc.re = fma(a.re, b.re, acc.re);
  acc.re = fma(-a.im, b.im, acc.re);
  acc.im = fma(a.re, b.im, acc.im);
  acc.im = fma(a.im, b.re, acc.im);
}
// acc += conj(a) b
__device__ __forceinline__ void FmaConj(double& acc, double a, double b) { acc = fma(a, b, acc); }
__device__ __forceinline__ void FmaConj(Complex& acc, Complex a, Complex b) {
  acc.re = fma(a.re, b.re, acc.re);
  acc.re = fma(a.im, b.im, acc.re);
  acc.im = fma(a.re, b.im, acc.im);
  acc.im = fma(-a.im, b.re, acc.im);
}
// the unit-modulus phase of x (1 for x = 0)
__device__ __forceinline__ double Phase(double x) { return x < 0.0 ? -1.0 : 1.0; }
__device__ __forceinline__ Complex Phase(Complex x) {
  const double m = sqrt(Abs2(x));
  return m > 0.0 ? Complex{x.re / m, x.im / m} : Complex{1.0, 0.0};
}

__device__ __forceinline__ double WarpSum(double x) {
  for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
  return x;
}

// A warp works on one sector: lanes, __syncwarp, shuffles.
struct WarpTeam {
  static constexpr int kSize = 32;
  __device__ __forceinline__ int rank() const { return threadIdx.x & 31; }
  __device__ __forceinline__ void sync() const { __syncwarp(); }
  __device__ __forceinline__ double sum(double v) const { return WarpSum(v); }  // in every lane
  __device__ __forceinline__ int any(int f) const { return __any_sync(0xffffffffu, f); }
};

// A team of TS lanes (8, 16 or 32) of one warp works on one sector (variant 3: several small sectors per warp). Its
// synchronisation, sums and votes involve its own lanes only, so the teams of a warp may run different code.
template <int TS>
struct SubTeam {
  static constexpr int kSize = TS;
  unsigned mask;  // the team's lanes
  __device__ __forceinline__ int rank() const { return threadIdx.x & (TS - 1); }
  __device__ __forceinline__ void sync() const { __syncwarp(mask); }
  __device__ __forceinline__ double sum(double v) const {  // in every lane of the team
    for (int offset = TS / 2; offset > 0; offset >>= 1) v += __shfl_xor_sync(mask, v, offset);
    return v;
  }
  __device__ __forceinline__ int any(int f) const { return __any_sync(mask, f); }
};

// A thread block works on one (large) sector.
struct BlockTeam {
  static constexpr int kSize = kBlockThreads;
  double* scratch;  // kBlockWarps doubles
  int* flag;
  __device__ __forceinline__ int rank() const { return threadIdx.x; }
  __device__ __forceinline__ void sync() const { __syncthreads(); }
  __device__ double sum(double v) const {  // in every thread
    v = WarpSum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    double total = 0.0;
    for (int w = 0; w < kBlockWarps; ++w) total += scratch[w];
    return total;
  }
  __device__ int any(int f) const {
    __syncthreads();
    if (threadIdx.x == 0) *flag = 0;
    __syncthreads();
    if (f) atomicOr(flag, 1);
    __syncthreads();
    return *flag;
  }
};

// Round-robin (circle) pairing of n2 (even) indices: pair t of step r.
__device__ __forceinline__ void Pair(int n2, int r, int t, int* p, int* q) {
  if (t == 0) {
    *p = n2 - 1;
    *q = r;
  } else {
    *p = (r + t) % (n2 - 1);
    *q = (r - t + (n2 - 1)) % (n2 - 1);
  }
  if (*p > *q) {
    const int x = *p;
    *p = *q;
    *q = x;
  }
}

// Cyclic Jacobi on the Hermitian n x n matrix G (row stride D), accumulating V (row stride D, set to the identity);
// the eigenvalues end on G's diagonal. cs: n doubles + 1, ph: n / 2 + 1 scalars.
template <typename T, typename Team>
__device__ void Jacobi(const Team& team, T* G, T* V, int n, int D, int max_sweeps, double tol, double* cs, T* ph) {
  const int me = team.rank();
  for (int e = me; e < n * n; e += Team::kSize) {
    const int i = e / n, j = e - i * n;
    T v;
    Zero(v);
    if (i == j) v = One(v);
    V[i * D + j] = v;
  }
  team.sync();
  if (n < 2) return;
  // Rotations are skipped below tol x trace(G) as well as below the relative bound: a Gram matrix's eigenvalues under
  // ~1e-15 of its trace are rounding noise, and their off-diagonal noise (~1e-16 trace) always exceeded the relative
  // bound tol sqrt(G_pp G_qq), so every eigh ran all max_sweeps sweeps (jobs 7462416, 7462661: ~120 us per op).
  double part = 0.0;
  for (int i = me; i < n; i += Team::kSize) part += fabs(Real(G[i * D + i]));
  const double abs_tol = tol * team.sum(part);
  const int n2 = n + (n & 1), half = n2 / 2;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    int rotated = 0;
    for (int r = 0; r < n2 - 1; ++r) {
      for (int t = me; t < half; t += Team::kSize) {
        int p, q;
        Pair(n2, r, t, &p, &q);
        double c = 1.0, s = 0.0;
        T e = One(G[0]);
        if (q < n) {
          const T b = G[p * D + q];
          const double ab = sqrt(Abs2(b));
          const double a = Real(G[p * D + p]), d = Real(G[q * D + q]);
          if (ab > tol * sqrt(fabs(a * d)) && ab > abs_tol && ab > 1e-300) {
            const double zeta = (d - a) / (2.0 * ab);
            const double tt = (zeta >= 0.0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
            c = 1.0 / sqrt(1.0 + tt * tt);
            s = tt * c;
            e = Phase(b);
            rotated = 1;
          }
        }
        cs[2 * t] = c;
        cs[2 * t + 1] = s;
        ph[t] = e;
      }
      team.sync();
      // rows: G <- U^H G (row p: c row_p - s e row_q; row q: s row_p + c e row_q)
      for (int w = me; w < half * n; w += Team::kSize) {
        const int t = w / n, l = w - t * n;
        if (cs[2 * t + 1] == 0.0) continue;
        int p, q;
        Pair(n2, r, t, &p, &q);
        const double c = cs[2 * t], s = cs[2 * t + 1];
        const T gp = G[p * D + l], eq = Mul(ph[t], G[q * D + l]);
        G[p * D + l] = Sub(Scale(gp, c), Scale(eq, s));
        G[q * D + l] = Add(Scale(gp, s), Scale(eq, c));
      }
      team.sync();
      // columns: X <- X U for G and V (col p: c x_p - s conj(e) x_q; col q: s x_p + c conj(e) x_q)
      for (int w = me; w < half * n; w += Team::kSize) {
        const int t = w / n, l = w - t * n;
        if (cs[2 * t + 1] == 0.0) continue;
        int p, q;
        Pair(n2, r, t, &p, &q);
        const double c = cs[2 * t], s = cs[2 * t + 1];
        const T ec = Conj(ph[t]);
        T xp = G[l * D + p], xq = Mul(G[l * D + q], ec);
        G[l * D + p] = Sub(Scale(xp, c), Scale(xq, s));
        G[l * D + q] = Add(Scale(xp, s), Scale(xq, c));
        xp = V[l * D + p];
        xq = Mul(V[l * D + q], ec);
        V[l * D + p] = Sub(Scale(xp, c), Scale(xq, s));
        V[l * D + q] = Add(Scale(xp, s), Scale(xq, c));
      }
      team.sync();
    }
    if (!team.any(rotated)) break;
  }
}

// Pair without the two integer divisions (0 <= r < n2 - 1, 0 <= t < n2 / 2): the same pairs.
__device__ __forceinline__ void PairFast(int n2, int r, int t, int* p, int* q) {
  const int m = n2 - 1;
  int a, b;
  if (t == 0) {
    a = m;
    b = r;
  } else {
    a = r + t;
    if (a >= m) a -= m;
    b = r - t;
    if (b < 0) b += m;
  }
  *p = a < b ? a : b;
  *q = a < b ? b : a;
}

// Jacobi with each round's rotations applied in one pass (TrotFactorOp2, TROT_FACTOR_KERNEL_VARIANT=2): the round's
// rotations act on disjoint index pairs, so G <- U^H G U and V <- V U split into 2 x 2 blocks, (pair ti, pair tj): a
// lane rotates its block's rows by ti, then its columns by tj (each entry the same operations, in the same order, as
// Jacobi's row pass then column pass), and V's rows {p_ti, q_ti} by tj. One pass of half^2 items and two
// synchronisations per round instead of two passes of half x n items and three (a 10 x 10 Gram matrix: 25 items, one
// per lane, against 2 x 50); the angles as Jacobi's.
template <typename T, typename Team>
__device__ void JacobiFused(const Team& team, T* G, T* V, int n, int D, int max_sweeps, double tol, double* cs,
                            T* ph) {
  const int me = team.rank();
  for (int e = me; e < n * n; e += Team::kSize) {
    const int i = e / n, j = e - i * n;
    T v;
    Zero(v);
    if (i == j) v = One(v);
    V[i * D + j] = v;
  }
  team.sync();
  if (n < 2) return;
  double part = 0.0;
  for (int i = me; i < n; i += Team::kSize) part += fabs(Real(G[i * D + i]));
  const double abs_tol = tol * team.sum(part);
  const int n2 = n + (n & 1), half = n2 / 2;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    int rotated = 0;
    for (int r = 0; r < n2 - 1; ++r) {
      for (int t = me; t < half; t += Team::kSize) {
        int p, q;
        PairFast(n2, r, t, &p, &q);
        double c = 1.0, s = 0.0;
        T e = One(G[0]);
        if (q < n) {
          const T b = G[p * D + q];
          const double ab = sqrt(Abs2(b));
          const double a = Real(G[p * D + p]), d = Real(G[q * D + q]);
          if (ab > tol * sqrt(fabs(a * d)) && ab > abs_tol && ab > 1e-300) {
            const double zeta = (d - a) / (2.0 * ab);
            const double tt = (zeta >= 0.0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
            c = 1.0 / sqrt(1.0 + tt * tt);
            s = tt * c;
            e = Phase(b);
            rotated = 1;
          }
        }
        cs[2 * t] = c;
        cs[2 * t + 1] = s;
        ph[t] = e;
      }
      team.sync();
      for (int w = me; w < half * half; w += Team::kSize) {
        const int ti = w / half, tj = w - ti * half;
        const double si = cs[2 * ti + 1], sj = cs[2 * tj + 1];
        if (si == 0.0 && sj == 0.0) continue;
        int pi, qi, pj, qj;
        PairFast(n2, r, ti, &pi, &qi);
        PairFast(n2, r, tj, &pj, &qj);
        const bool hi = qi < n, hj = qj < n;  // the padding index of an odd n has no row or column
        T zero;
        Zero(zero);
        T g_pp = G[pi * D + pj];
        T g_pq = hj ? G[pi * D + qj] : zero;
        T g_qp = hi ? G[qi * D + pj] : zero;
        T g_qq = hi && hj ? G[qi * D + qj] : zero;
        if (si != 0.0) {  // rows: p <- c p - s e q, q <- s p + c e q (Jacobi's row pass)
          const double c = cs[2 * ti];
          T eq = Mul(ph[ti], g_qp);
          T np = Sub(Scale(g_pp, c), Scale(eq, si));
          g_qp = Add(Scale(g_pp, si), Scale(eq, c));
          g_pp = np;
          eq = Mul(ph[ti], g_qq);
          np = Sub(Scale(g_pq, c), Scale(eq, si));
          g_qq = Add(Scale(g_pq, si), Scale(eq, c));
          g_pq = np;
        }
        if (sj != 0.0) {  // columns: p <- c p - s conj(e) q, q <- s p + c conj(e) q (Jacobi's column pass)
          const double c = cs[2 * tj];
          const T ec = Conj(ph[tj]);
          T xq = Mul(g_pq, ec);
          T np = Sub(Scale(g_pp, c), Scale(xq, sj));
          g_pq = Add(Scale(g_pp, sj), Scale(xq, c));
          g_pp = np;
          xq = Mul(g_qq, ec);
          np = Sub(Scale(g_qp, c), Scale(xq, sj));
          g_qq = Add(Scale(g_qp, sj), Scale(xq, c));
          g_qp = np;
          for (int side = 0; side < 2; ++side) {  // V's rows p_ti and q_ti
            const int l = side == 0 ? pi : qi;
            if (side == 1 && !hi) break;
            const T xp = V[l * D + pj];
            const T xv = Mul(V[l * D + qj], ec);
            V[l * D + pj] = Sub(Scale(xp, c), Scale(xv, sj));
            V[l * D + qj] = Add(Scale(xp, sj), Scale(xv, c));
          }
        }
        G[pi * D + pj] = g_pp;
        if (hj) G[pi * D + qj] = g_pq;
        if (hi) G[qi * D + pj] = g_qp;
        if (hi && hj) G[qi * D + qj] = g_qq;
      }
      team.sync();
    }
    if (!team.any(rotated)) break;
  }
}

struct Op {
  const int32_t* jobs;
  const int32_t* index;
  int n_jobs, spins, n_rows, n_cols, K, D, max_sweeps;
  double tol;
};

// Bytes of one sector's workspace (also factor_kernel.item_bytes), 16-byte aligned.
__host__ __device__ __forceinline__ size_t ItemBytes(int D, size_t elem) {
  const size_t bytes = 3 * static_cast<size_t>(D) * D * elem + 2 * static_cast<size_t>(D) * elem +
                       2 * static_cast<size_t>(D) * sizeof(double) + static_cast<size_t>(D) * sizeof(int);
  return (bytes + 15) / 16 * 16;
}

// One (walker n, sector job) by one team, its workspace at `raw`.
template <typename T, bool kFused, typename Team>
__device__ void FactorItem(const Team& team, unsigned char* raw, const T* __restrict__ M, T* __restrict__ Q,
                           T* __restrict__ R, const Op& op, int64_t n, int job) {
  const int me = team.rank();
  const int D = op.D;
  T* B = reinterpret_cast<T*>(raw);  // (nr, nc), row stride D
  T* W = B + D * D;                  // the Gram matrix, or the QR's reflectors (column j: v_j)
  T* X = W + D * D;                  // the eigenvectors, or Q
  T* vec = X + D * D;                // 2 D scalars: the rotations' phases, the reflectors' tau
  double* dvec = reinterpret_cast<double*>(vec + 2 * D);  // 2 D doubles: the rotations' (c, s)
  int* order = reinterpret_cast<int*>(dvec + 2 * D);      // D ints

  const int32_t* jb = op.jobs + 8 * job;
  const int sigma = jb[0], kind = jb[1], nr = jb[2], nc = jb[3], rank = jb[4], offset = jb[5];
  if (sigma < 0 || sigma >= op.spins || nr <= 0 || nc <= 0 || nr > D || nc > D || rank <= 0 || offset < 0 ||
      offset + rank > op.K) {
    return;  // a bad job (host bug): leave its zeros
  }
  const int32_t* rows = op.index + jb[6];
  const int32_t* cols = rows + nr;
  const int64_t K = op.K, n_cols = op.n_cols;
  const T* m = M + (n * op.spins + sigma) * static_cast<int64_t>(op.n_rows) * n_cols;
  T* q = Q + (n * op.spins + sigma) * static_cast<int64_t>(op.n_rows) * K;
  T* r = R + (n * op.spins + sigma) * K * n_cols;

  for (int e = me; e < nr * nc; e += Team::kSize) {
    const int i = e / nc, j = e - i * nc;
    B[i * D + j] = m[static_cast<int64_t>(rows[i]) * n_cols + cols[j]];
  }
  team.sync();

  if (kind == 0) {  // row1: Q = 1, R = B
    if (me == 0) q[static_cast<int64_t>(rows[0]) * K + offset] = One(B[0]);
    for (int j = me; j < nc; j += Team::kSize) r[offset * n_cols + cols[j]] = B[j];
    return;
  }
  if (kind == 1) {  // col1: Q = B / |B| (e_0 for a zero column), R = |B|
    double part = 0.0;
    for (int i = me; i < nr; i += Team::kSize) part += Abs2(B[i * D]);
    const double norm = sqrt(team.sum(part));
    for (int i = me; i < nr; i += Team::kSize) {
      T v;
      Zero(v);
      if (norm > 0.0) {
        v = Scale(B[i * D], 1.0 / norm);
      } else if (i == 0) {
        v = One(v);
      }
      q[static_cast<int64_t>(rows[i]) * K + offset] = v;
    }
    if (me == 0) r[offset * n_cols + cols[0]] = Scale(One(B[0]), norm);
    return;
  }

  if (kind == 2) {  // exact QR, Householder: A = B (in place), reflectors in W's columns, Q in X
    T* tau = vec;
    for (int j = 0; j < rank; ++j) {
      double part = 0.0;
      for (int i = j + me; i < nr; i += Team::kSize) part += Abs2(B[i * D + j]);
      const double norm2 = team.sum(part);
      const T alpha = B[j * D + j];
      const double nrm = sqrt(norm2);
      T beta;
      Zero(beta);
      double vnorm2 = 0.0;
      if (nrm > 0.0) {
        beta = Scale(Phase(alpha), -nrm);  // -phase(alpha) |x|: no cancellation in alpha - beta
        vnorm2 = norm2 - Abs2(alpha) + Abs2(Sub(alpha, beta));
      }
      for (int i = me; i < nr; i += Team::kSize) {  // v = x - beta e_0 into W's column j (zero above j)
        T v;
        Zero(v);
        if (vnorm2 > 0.0 && i >= j) v = i == j ? Sub(alpha, beta) : B[i * D + j];
        W[i * D + j] = v;
      }
      if (me == 0) {
        T t;
        Zero(t);
        if (vnorm2 > 0.0) t = Scale(One(t), 2.0 / vnorm2);
        tau[j] = t;
      }
      team.sync();
      if (vnorm2 > 0.0) {  // A[j:, c] -= tau v (v^H A[j:, c]) for the columns c > j
        for (int c = j + 1 + me; c < nc; c += Team::kSize) {
          T w;
          Zero(w);
          for (int i = j; i < nr; ++i) FmaConj(w, W[i * D + j], B[i * D + c]);
          const T tw = Mul(tau[j], w);
          for (int i = j; i < nr; ++i) B[i * D + c] = Sub(B[i * D + c], Mul(W[i * D + j], tw));
        }
        team.sync();
        for (int i = j + me; i < nr; i += Team::kSize) {  // column j becomes (beta, 0, ...)
          T v;
          Zero(v);
          B[i * D + j] = i == j ? beta : v;
        }
      }
      team.sync();
    }
    for (int e = me; e < rank * nc; e += Team::kSize) {  // R: the first `rank` rows of the triangle
      const int i = e / nc, c = e - i * nc;
      T v;
      Zero(v);
      if (c >= i) v = B[i * D + c];
      r[(offset + i) * n_cols + cols[c]] = v;
    }
    for (int e = me; e < nr * rank; e += Team::kSize) {  // Q = H_0 ... H_{rank-1} I[:, :rank], last reflector first
      const int i = e / rank, c = e - i * rank;
      T v;
      Zero(v);
      if (i == c) v = One(v);
      X[i * D + c] = v;
    }
    team.sync();
    for (int j = rank - 1; j >= 0; --j) {
      for (int c = me; c < rank; c += Team::kSize) {
        T w;
        Zero(w);
        for (int i = j; i < nr; ++i) FmaConj(w, W[i * D + j], X[i * D + c]);
        const T tw = Mul(tau[j], w);
        for (int i = j; i < nr; ++i) X[i * D + c] = Sub(X[i * D + c], Mul(W[i * D + j], tw));
      }
      team.sync();
    }
    for (int e = me; e < nr * rank; e += Team::kSize) {
      const int i = e / rank, c = e - i * rank;
      q[static_cast<int64_t>(rows[i]) * K + offset + c] = X[i * D + c];
    }
    return;
  }

  // truncating eigh: the Gram matrix of the smaller side
  const bool row_side = kind == 3;
  const int g = row_side ? nr : nc;
  for (int e = me; e < g * g; e += Team::kSize) {
    const int i = e / g, l = e - i * g;
    T v;
    Zero(v);
    if (row_side) {  // (B B^H)[i, l] = sum_j B[i, j] conj(B[l, j])
      for (int j = 0; j < nc; ++j) FmaConj(v, B[l * D + j], B[i * D + j]);
    } else {  // (B^H B)[i, l] = sum_j conj(B[j, i]) B[j, l]
      for (int j = 0; j < nr; ++j) FmaConj(v, B[j * D + i], B[j * D + l]);
    }
    W[i * D + l] = v;
  }
  team.sync();
  if constexpr (kFused) {  // a template parameter, not a runtime flag: the variant-1 kernels compile as before
    JacobiFused(team, W, X, g, D, op.max_sweeps, op.tol > 0.0 ? op.tol : 1e-15, dvec, vec);
  } else {
    Jacobi(team, W, X, g, D, op.max_sweeps, op.tol > 0.0 ? op.tol : 1e-15, dvec, vec);
  }
  if (me == 0) {  // the `rank` largest eigenvalues, in decreasing order
    for (int i = 0; i < g; ++i) order[i] = i;
    for (int a = 0; a < rank && a < g; ++a) {
      int best = a;
      for (int b = a + 1; b < g; ++b) {
        if (Real(W[order[b] * D + order[b]]) > Real(W[order[best] * D + order[best]])) best = b;
      }
      const int x = order[a];
      order[a] = order[best];
      order[best] = x;
    }
  }
  team.sync();
  const int k = rank < g ? rank : g;
  if (row_side) {  // Q = V_k, R = V_k^H B
    for (int e = me; e < nr * k; e += Team::kSize) {
      const int i = e / k, c = e - i * k;
      q[static_cast<int64_t>(rows[i]) * K + offset + c] = X[i * D + order[c]];
    }
    for (int e = me; e < k * nc; e += Team::kSize) {
      const int c = e / nc, j = e - c * nc;
      T v;
      Zero(v);
      for (int i = 0; i < nr; ++i) FmaConj(v, X[i * D + order[c]], B[i * D + j]);
      r[(offset + c) * n_cols + cols[j]] = v;
    }
  } else {  // s = sqrt(lambda), Q = B V_k / s, R = s V_k^H
    for (int e = me; e < nr * k; e += Team::kSize) {
      const int i = e / k, c = e - i * k;
      const double lam = Real(W[order[c] * D + order[c]]);
      const double sk = sqrt(lam > 0.0 ? lam : 0.0);
      T v;
      Zero(v);
      for (int j = 0; j < nc; ++j) Fma(v, B[i * D + j], X[j * D + order[c]]);
      q[static_cast<int64_t>(rows[i]) * K + offset + c] = Scale(v, 1.0 / (sk > 0.0 ? sk : 1.0));
    }
    for (int e = me; e < k * nc; e += Team::kSize) {
      const int c = e / nc, j = e - c * nc;
      const double lam = Real(W[order[c] * D + order[c]]);
      const double sk = sqrt(lam > 0.0 ? lam : 0.0);
      r[(offset + c) * n_cols + cols[j]] = Scale(Conj(X[j * D + order[c]]), sk);
    }
  }
}

// Small sectors: warps_per_block sectors per thread block, one warp each.
template <typename T, bool kFused>
__global__ void FactorWarps(const T* __restrict__ M, T* __restrict__ Q, T* __restrict__ R, Op op, int64_t items,
                            int warps_per_block, int item_bytes) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int64_t item = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
  if (warp >= warps_per_block || item >= items) return;  // the whole warp: no __syncthreads below
  WarpTeam team;
  FactorItem<T, kFused>(team, shared_raw + static_cast<size_t>(warp) * item_bytes, M, Q, R, op, item / op.n_jobs,
                        static_cast<int>(item % op.n_jobs));
}

// Variant 3 (TrotFactorOp3, TROT_FACTOR_KERNEL_VARIANT=3): a team of TS lanes per sector, 256 / TS teams per block.
// Nsight Compute (job 7466310, 400 walkers) found the one-warp-per-sector kernel with 14-17 of its 32 lanes active
// (the walker-bond-16 sectors are at most 10 x 10) and 96 registers (2 blocks per SM). Here an op's sectors of at most
// 4 (8) rows and columns take 8 (16) lanes; the teams of a warp are consecutive walkers of the same sector (item =
// job x batch + walker), so they run the same code (same kind and size) and differ only in their data (the Jacobi
// sweeps). __launch_bounds__(256, 3): at most 80 registers, three blocks per SM.
template <typename T, bool kFused, int TS>
__global__ void __launch_bounds__(256, 3)
    FactorTeams(const T* __restrict__ M, T* __restrict__ Q, T* __restrict__ R, Op op, int64_t items, int64_t batch,
                int teams_per_block, int item_bytes) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  const int team = static_cast<int>(threadIdx.x) / TS;
  const int64_t item = static_cast<int64_t>(blockIdx.x) * teams_per_block + team;
  if (team >= teams_per_block || item >= items) return;  // the whole team: its syncs involve no other lane
  SubTeam<TS> t;
  const int lane = static_cast<int>(threadIdx.x & 31);
  t.mask = TS == 32 ? 0xffffffffu : (((1u << TS) - 1u) << (lane / TS * TS));
  FactorItem<T, kFused>(t, shared_raw + static_cast<size_t>(team) * item_bytes, M, Q, R, op, item % batch,
                        static_cast<int>(item / batch));
}

// Large sectors: one per thread block.
template <typename T, bool kFused>
__global__ void __launch_bounds__(kBlockThreads)
    FactorBlocks(const T* __restrict__ M, T* __restrict__ Q, T* __restrict__ R, Op op) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  __shared__ double scratch[kBlockWarps];
  __shared__ int flag;
  BlockTeam team{scratch, &flag};
  const int64_t item = blockIdx.x;
  FactorItem<T, kFused>(team, shared_raw, M, Q, R, op, item / op.n_jobs, static_cast<int>(item % op.n_jobs));
}

ffi::Error Invalid(const std::string& what) { return ffi::Error::InvalidArgument("factor_op: " + what); }

ffi::Error CudaError(cudaError_t error, const std::string& what) {
  return ffi::Error::Internal("factor_op: " + what + ": " + cudaGetErrorString(error));
}

int DeviceOptIn() {
  int device = 0, limit = 48 * 1024;
  if (cudaGetDevice(&device) == cudaSuccess) {
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  }
  return limit;
}

template <typename Kernel>
int OptInLimit(Kernel kernel) {
  cudaFuncAttributes attributes{};
  const int used = cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess
                       ? static_cast<int>(attributes.sharedSizeBytes) : 4096;
  return DeviceOptIn() - used;
}

// dynamic shared memory each kernel may use (raised once, by TrotFactorOpInit or on first need)
// [complex warps, complex blocks, double warps, double blocks] for Jacobi, then the same four for JacobiFused
int opted[8] = {48 * 1024, 48 * 1024, 48 * 1024, 48 * 1024, 48 * 1024, 48 * 1024, 48 * 1024, 48 * 1024};

template <typename Kernel>
cudaError_t OptIn(Kernel kernel, int bytes, int* slot) {
  if (bytes <= *slot) return cudaSuccess;
  const cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (error == cudaSuccess) *slot = bytes;
  return error;
}

// dynamic shared memory each FactorTeams<T, true, TS> may use: [complex][TS 8, 16, 32]
int opted_teams[2][3] = {{48 * 1024, 48 * 1024, 48 * 1024}, {48 * 1024, 48 * 1024, 48 * 1024}};
constexpr int kTeamSmem = 75 * 1024;  // per block of teams: three blocks per SM

int TeamSlot(int ts) { return ts == 8 ? 0 : (ts == 16 ? 1 : 2); }

// Variant 3's launch for sectors of at most D rows and columns: teams of TS lanes, as many per block (at most 256 / TS)
// as kTeamSmem holds.
template <typename T, int TS>
ffi::Error LaunchTeams(cudaStream_t stream, const T* mp, T* qp, T* rp, const Op& op, int64_t batch, int64_t items,
                       size_t item) {
  const int limit = OptInLimit(FactorTeams<T, true, TS>);
  const size_t budget = static_cast<size_t>(limit < kTeamSmem ? limit : kTeamSmem);
  int tpb = 256 / TS;
  while (tpb > 1 && static_cast<size_t>(tpb) * item > budget) --tpb;
  const size_t bytes = static_cast<size_t>(tpb) * item;
  if (bytes > static_cast<size_t>(limit)) return Invalid("a sector does not fit a team");
  cudaError_t error = OptIn(FactorTeams<T, true, TS>, static_cast<int>(bytes),
                            &opted_teams[sizeof(T) == sizeof(Complex) ? 1 : 0][TeamSlot(TS)]);
  if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit");
  const int64_t blocks = (items + tpb - 1) / tpb;
  if (blocks > 2147483647LL) return Invalid("too many thread blocks for one launch");
  FactorTeams<T, true, TS><<<static_cast<unsigned>(blocks), TS * tpb, bytes, stream>>>(
      mp, qp, rp, op, items, batch, tpb, static_cast<int>(item));
  error = cudaGetLastError();
  if (error != cudaSuccess) return CudaError(error, "launching the factorisation kernel (teams)");
  return ffi::Error::Success();
}

template <typename T, bool kFused>
ffi::Error Launch(cudaStream_t stream, const ffi::AnyBuffer& m, ffi::AnyBuffer& q, ffi::AnyBuffer& r, int64_t batch,
                  const Op& op, int warp_max_dim, int warps_per_block, int slot, bool teams = false) {
  cudaError_t error = cudaMemsetAsync(q.untyped_data(), 0, q.size_bytes(), stream);
  if (error != cudaSuccess) return CudaError(error, "zeroing Q");
  error = cudaMemsetAsync(r.untyped_data(), 0, r.size_bytes(), stream);
  if (error != cudaSuccess) return CudaError(error, "zeroing R");
  const int64_t items = batch * op.n_jobs;
  if (items == 0) return ffi::Error::Success();
  const T* mp = static_cast<const T*>(m.untyped_data());
  T* qp = static_cast<T*>(q.untyped_data());
  T* rp = static_cast<T*>(r.untyped_data());
  const size_t item = ItemBytes(op.D, sizeof(T));
  if (teams && op.D <= warp_max_dim) {  // variant 3 (fused Jacobi only)
    if constexpr (kFused) {
      if (op.D <= 4) return LaunchTeams<T, 8>(stream, mp, qp, rp, op, batch, items, item);
      if (op.D <= 8) return LaunchTeams<T, 16>(stream, mp, qp, rp, op, batch, items, item);
      return LaunchTeams<T, 32>(stream, mp, qp, rp, op, batch, items, item);
    }
  }
  if (op.D <= warp_max_dim) {
    int wpb = warps_per_block < 1 ? 1 : (warps_per_block > 32 ? 32 : warps_per_block);
    while (wpb > 1 && wpb * item > static_cast<size_t>(OptInLimit(FactorWarps<T, kFused>))) --wpb;
    const size_t bytes = wpb * item;
    if (bytes > static_cast<size_t>(OptInLimit(FactorWarps<T, kFused>))) {
      return Invalid("a sector does not fit a warp");
    }
    error = OptIn(FactorWarps<T, kFused>, static_cast<int>(bytes), &opted[slot]);
    if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit");
    const int64_t blocks = (items + wpb - 1) / wpb;
    if (blocks > 2147483647LL) return Invalid("too many thread blocks for one launch");
    FactorWarps<T, kFused><<<static_cast<unsigned>(blocks), 32 * wpb, bytes, stream>>>(mp, qp, rp, op, items, wpb,
                                                                               static_cast<int>(item));
  } else {
    if (item > static_cast<size_t>(OptInLimit(FactorBlocks<T, kFused>))) {
      return Invalid("sectors of " + std::to_string(op.D) + " need " + std::to_string(item) + " bytes");
    }
    error = OptIn(FactorBlocks<T, kFused>, static_cast<int>(item), &opted[slot + 1]);
    if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit");
    if (items > 2147483647LL) return Invalid("too many thread blocks for one launch");
    FactorBlocks<T, kFused><<<static_cast<unsigned>(items), kBlockThreads, item, stream>>>(mp, qp, rp, op);
  }
  error = cudaGetLastError();
  if (error != cudaSuccess) return CudaError(error, "launching the factorisation kernel");
  return ffi::Error::Success();
}

ffi::Error FactorOpCommon(cudaStream_t stream, ffi::AnyBuffer m, ffi::AnyBuffer jobs, ffi::AnyBuffer index,
                          ffi::Result<ffi::AnyBuffer> q, ffi::Result<ffi::AnyBuffer> r, int64_t max_dim,
                          int64_t max_sweeps, double tol, int64_t warp_max_dim, int64_t warps_per_block, int fused,
                          int teams = 0) {
  const ffi::DataType type = m.element_type();
  if (type != ffi::DataType::F64 && type != ffi::DataType::C128) return Invalid("M must be float64 or complex128");
  if (q->element_type() != type || r->element_type() != type) return Invalid("Q and R must have M's dtype");
  if (jobs.element_type() != ffi::DataType::S32 || index.element_type() != ffi::DataType::S32) {
    return Invalid("jobs and index must be int32");
  }
  const auto md = m.dimensions(), qd = q->dimensions(), rd = r->dimensions();
  if (md.size() < 3 || qd.size() != md.size() || rd.size() != md.size()) return Invalid("M, Q and R ranks");
  const size_t lead = md.size() - 3;
  int64_t batch = 1;
  for (size_t d = 0; d < lead; ++d) {
    if (qd[d] != md[d] || rd[d] != md[d]) return Invalid("M, Q and R batch dimensions differ");
    batch *= md[d];
  }
  Op op{};
  op.jobs = static_cast<const int32_t*>(jobs.untyped_data());
  op.index = static_cast<const int32_t*>(index.untyped_data());
  op.spins = static_cast<int>(md[lead]);
  op.n_rows = static_cast<int>(md[lead + 1]);
  op.n_cols = static_cast<int>(md[lead + 2]);
  op.K = static_cast<int>(qd[lead + 2]);
  if (qd[lead] != op.spins || qd[lead + 1] != op.n_rows || rd[lead] != op.spins || rd[lead + 1] != op.K ||
      rd[lead + 2] != op.n_cols) {
    return Invalid("Q (spins, n_rows, K) and R (spins, K, n_cols) do not match M");
  }
  if (jobs.element_count() % 8 != 0) return Invalid("jobs must be (n_jobs, 8)");
  op.n_jobs = static_cast<int>(jobs.element_count() / 8);
  if (max_dim < 1 || max_dim > 256) return Invalid("max_dim must be in [1, 256]");
  if (max_sweeps < 1) return Invalid("max_sweeps must be positive");
  op.D = static_cast<int>(max_dim);
  op.max_sweeps = static_cast<int>(max_sweeps);
  op.tol = tol;
  const int wmd = static_cast<int>(warp_max_dim), wpb = static_cast<int>(warps_per_block);
  if (type == ffi::DataType::C128) {
    return fused ? Launch<Complex, true>(stream, m, *q, *r, batch, op, wmd, wpb, 4, teams != 0)
                 : Launch<Complex, false>(stream, m, *q, *r, batch, op, wmd, wpb, 0);
  }
  return fused ? Launch<double, true>(stream, m, *q, *r, batch, op, wmd, wpb, 6, teams != 0)
               : Launch<double, false>(stream, m, *q, *r, batch, op, wmd, wpb, 2);
}

ffi::Error FactorOpImpl(cudaStream_t stream, ffi::AnyBuffer m, ffi::AnyBuffer jobs, ffi::AnyBuffer index,
                        ffi::Result<ffi::AnyBuffer> q, ffi::Result<ffi::AnyBuffer> r, int64_t max_dim,
                        int64_t max_sweeps, double tol, int64_t warp_max_dim, int64_t warps_per_block) {
  return FactorOpCommon(stream, m, jobs, index, q, r, max_dim, max_sweeps, tol, warp_max_dim, warps_per_block, 0);
}

ffi::Error FactorOp2Impl(cudaStream_t stream, ffi::AnyBuffer m, ffi::AnyBuffer jobs, ffi::AnyBuffer index,
                         ffi::Result<ffi::AnyBuffer> q, ffi::Result<ffi::AnyBuffer> r, int64_t max_dim,
                         int64_t max_sweeps, double tol, int64_t warp_max_dim, int64_t warps_per_block) {
  return FactorOpCommon(stream, m, jobs, index, q, r, max_dim, max_sweeps, tol, warp_max_dim, warps_per_block, 1);
}

ffi::Error FactorOp3Impl(cudaStream_t stream, ffi::AnyBuffer m, ffi::AnyBuffer jobs, ffi::AnyBuffer index,
                         ffi::Result<ffi::AnyBuffer> q, ffi::Result<ffi::AnyBuffer> r, int64_t max_dim,
                         int64_t max_sweeps, double tol, int64_t warp_max_dim, int64_t warps_per_block) {
  return FactorOpCommon(stream, m, jobs, index, q, r, max_dim, max_sweeps, tol, warp_max_dim, warps_per_block, 1, 1);
}

// =====================================================================================================================
// The Givens angles of the conversion (engine.device_channel_angles, utils.channel_angles) in one launch:
// TrotGivensAngles (trot.gmps.factor_kernel.givens_angles, TROT_ANGLES_KERNEL=1, 2026-11-20)
// =====================================================================================================================
//
// A walker's conversion to an MPS starts with the angles of its Givens circuit (Fishman-White): for every window
// [k, k + B) of the orbital plan with B > 1, in order, the Gram matrix G = W W^H of the window's rows W (B x N) of the
// rows rotated so far, G's eigenvector v of the largest eigenvalue (an occupied mode) or the smallest (an empty one),
// v's phase fixed against the plan's reference (utils.align_mode), and the B - 1 Givens rotations that move v onto row
// k (utils.givens, applied by utils.rotate_rows). Each window takes the rows the previous ones rotated, so XLA runs
// them one after the other: on YC5x40 U15 (174 windows of B <= 32) that was 174 batched cuSOLVER Jacobi calls of ~1 ms
// and ~1800 small kernels per conversion, 276 ms of its 727 ms at 200 walkers (job 7506940). Here one warp does all
// windows of one (walker, spin channel): its rows in global memory (the rows output, copied from C first: ~0.3 MB per
// walker and channel, L2-resident), the window staged kAngleChunk columns at a time into shared memory to form G,
// JacobiFused for G's eigenvectors, the scalar chain of the rotations on one lane, and on every lane the rotations of
// its own columns (a column's B - 1 rotations involve that column only: no synchronisation between them).
//
// Inputs (row-major; any leading batch dimensions on C, none or ones on the tables):
//   C         (..., spins, L, N)  float64 or complex128, orthonormal columns
//   blocks    (n_blocks, 4) int32  per window with B > 1, in plan order: k, B, offset of its reference in refs, first
//             gate
//   occupied  (spins, n_blocks) int32  1: the largest eigenvalue's vector, 0: the smallest
//   refs      (spins, n_refs) C's dtype  the windows' reference modes (OrbitalPlan.references), one after the other
// Attributes: max_b (the largest B), max_sweeps and tol (JacobiFused's), warps_per_block.
// Outputs:
//   gates     (..., spins, n_gates, 2)  complex: utils.givens' (c, s); real: (theta, 0), theta = atan2(v_next, v_prev).
//             The window's rotation of rows (k + j - 1, k + j), j = B - 1 .. 1, is gate first + (B - 1 - j)
//             (channel_angles' order).
//   rows      (..., spins, L, N)  the rotated rows (device_channel_angles' rows: the conversion's gauge)
// The eigenvectors come from Jacobi, not cuSOLVER: where a window's extreme eigenvalue is degenerate (to rounding) the
// two can pick different vectors of its eigenspace, an equally valid circuit (the tests use walkers without such ties).

constexpr int kAngleChunk = 16;        // the window's columns staged per pass (factor_kernel.ANGLE_CHUNK)
constexpr int kAngleSmem = 96 * 1024;  // shared memory per block of warps (factor_kernel.ANGLE_SMEM)

struct AngleTables {
  const int32_t* blocks;
  const int32_t* occupied;
  int n_blocks, n_gates, n_refs, spins, L, N, D, max_sweeps;
  double tol;
};

// One warp's workspace for windows of up to D rows (factor_kernel.angles_shared_bytes), 16-byte aligned: the staged
// window (D x kAngleChunk), G and V (D x D), v (D), the chain's (c, s) (2 D), JacobiFused's phases (D / 2 + 1) and its
// rotations' (c, s) (D + 2 doubles).
__host__ __device__ __forceinline__ size_t AngleItemBytes(int D, size_t elem) {
  const size_t d = static_cast<size_t>(D);
  const size_t scalars = d * kAngleChunk + 2 * d * d + 3 * d + d / 2 + 1;
  return (scalars * elem + (d + 2) * sizeof(double) + 15) / 16 * 16;
}

__device__ __forceinline__ double DropImag(double x) { return x; }
__device__ __forceinline__ Complex DropImag(Complex x) { return Complex{x.re, 0.0}; }

// utils.givens on (a, b): the rotation's (c, s) and the gate's two outputs
__device__ __forceinline__ void MakeGivens(double a, double b, double* c, double* s, double* g0, double* g1) {
  const double theta = atan2(b, a);
  *c = cos(theta);
  *s = sin(theta);
  *g0 = theta;
  *g1 = 0.0;
}
__device__ __forceinline__ void MakeGivens(Complex a, Complex b, Complex* c, Complex* s, Complex* g0, Complex* g1) {
  const double r = sqrt(Abs2(a) + Abs2(b));
  if (r > 0.0) {
    *c = Complex{a.re / r, -a.im / r};
    *s = Complex{b.re / r, -b.im / r};
  } else {
    *c = Complex{1.0, 0.0};
    *s = Complex{0.0, 0.0};
  }
  *g0 = *c;
  *g1 = *s;
}

// conj(ref) v accumulated into (re, im) (real: ref v into re)
__device__ __forceinline__ void AlignTerm(double ref, double v, double* re, double*) { *re = fma(ref, v, *re); }
__device__ __forceinline__ void AlignTerm(Complex ref, Complex v, double* re, double* im) {
  *re = fma(ref.re, v.re, *re);
  *re = fma(ref.im, v.im, *re);
  *im = fma(ref.re, v.im, *im);
  *im = fma(-ref.im, v.re, *im);
}
// utils.align_mode given dot = ref^H v = (re, im): real -v where dot < 0; complex v conj(dot / |dot|), v where dot = 0
__device__ __forceinline__ double Align(double v, double re, double) { return re < 0.0 ? -v : v; }
__device__ __forceinline__ Complex Align(Complex v, double re, double im) {
  const double size = sqrt(re * re + im * im);
  if (!(size > 0.0)) return v;
  return Mul(v, Complex{re / size, -im / size});
}

// One warp per (walker, spin channel): item = walker x spins + spin.
template <typename T>
__global__ void GivensAngles(const T* __restrict__ C, const T* __restrict__ refs_all, T* __restrict__ gates,
                             T* __restrict__ rows, AngleTables tb, int64_t items, int warps_per_block,
                             int item_bytes) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int64_t item = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
  if (warp >= warps_per_block || item >= items) return;  // the whole warp: no __syncthreads below
  WarpTeam team;
  const int me = team.rank();
  const int D = tb.D, N = tb.N;
  const int sigma = static_cast<int>(item % tb.spins);
  T* Wc = reinterpret_cast<T*>(shared_raw + static_cast<size_t>(warp) * item_bytes);  // (D, kAngleChunk)
  T* G = Wc + D * kAngleChunk;  // (D, D): the Gram matrix, then its eigenvalues on the diagonal
  T* V = G + D * D;             // (D, D): the eigenvectors (columns)
  T* vec = V + D * D;           // (D): the chosen mode, aligned
  T* chain = vec + D;           // (2 D): the window's rotations' (c, s), in application order
  T* ph = chain + 2 * D;        // JacobiFused's phases
  double* cs = reinterpret_cast<double*>(ph + D / 2 + 1);  // JacobiFused's (c, s)

  const int64_t LN = static_cast<int64_t>(tb.L) * N;
  const T* c = C + item * LN;
  T* x = rows + item * LN;
  T* out = gates + item * 2 * static_cast<int64_t>(tb.n_gates);
  const T* refs = refs_all + static_cast<int64_t>(sigma) * tb.n_refs;
  for (int64_t e = me; e < LN; e += 32) x[e] = c[e];
  team.sync();
  for (int b = 0; b < tb.n_blocks; ++b) {
    const int32_t* blk = tb.blocks + 4 * b;
    const int k = blk[0], B = blk[1], ref0 = blk[2], gate0 = blk[3];
    if (B < 2 || B > D || k < 0 || k + B > tb.L || ref0 < 0 || ref0 + B > tb.n_refs || gate0 < 0 ||
        gate0 + B - 1 > tb.n_gates) {
      continue;  // a bad table row (a host bug): its gates stay zero
    }
    const bool occupied = tb.occupied[sigma * tb.n_blocks + b] != 0;
    T* xw = x + static_cast<int64_t>(k) * N;  // the window's first row

    // G = W W^H (upper triangle), the window staged kAngleChunk columns at a time
    for (int e = me; e < B * B; e += 32) Zero(G[(e / B) * D + e % B]);
    for (int c0 = 0; c0 < N; c0 += kAngleChunk) {
      const int cw = N - c0 < kAngleChunk ? N - c0 : kAngleChunk;
      team.sync();  // the previous chunk's products are done with Wc
      for (int e = me; e < B * cw; e += 32) {
        const int i = e / cw, l = e - i * cw;
        Wc[i * kAngleChunk + l] = xw[static_cast<int64_t>(i) * N + c0 + l];
      }
      team.sync();
      for (int e = me; e < B * B; e += 32) {
        const int i = e / B, j = e - i * B;
        if (i > j) continue;
        T acc = G[i * D + j];
        for (int l = 0; l < cw; ++l) FmaConj(acc, Wc[j * kAngleChunk + l], Wc[i * kAngleChunk + l]);  // W_il W_jl^*
        G[i * D + j] = acc;
      }
    }
    team.sync();
    for (int e = me; e < B * B; e += 32) {  // the lower triangle, and a real diagonal
      const int i = e / B, j = e - i * B;
      if (i > j) G[i * D + j] = Conj(G[j * D + i]);
      if (i == j) G[i * D + j] = DropImag(G[i * D + j]);
    }
    team.sync();
    JacobiFused<T, WarpTeam>(team, G, V, B, D, tb.max_sweeps, tb.tol, cs, ph);
    team.sync();

    // the extreme eigenvalue's index: the largest (value, index) for an occupied mode, else the smallest
    double best = 0.0;
    int pick = -1;
    for (int i = me; i < B; i += 32) {
      const double value = Real(G[i * D + i]);
      if (pick < 0 || (occupied ? value >= best : value < best)) {
        best = value;
        pick = i;
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      const double other = __shfl_xor_sync(0xffffffffu, best, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, pick, offset);
      if (oi >= 0 && (pick < 0 || (occupied ? (other > best || (other == best && oi > pick))
                                            : (other < best || (other == best && oi < pick))))) {
        best = other;
        pick = oi;
      }
    }
    if (pick < 0) pick = 0;  // NaN eigenvalues (a broken walker): any column

    // align_mode against the window's reference
    double re = 0.0, im = 0.0;
    for (int i = me; i < B; i += 32) AlignTerm(refs[ref0 + i], V[i * D + pick], &re, &im);
    re = team.sum(re);
    im = team.sum(im);
    for (int i = me; i < B; i += 32) vec[i] = Align(V[i * D + pick], re, im);
    team.sync();

    // the rotations' chain (channel_angles: v[j - 1] <- c v[j - 1] + s v[j]), on one lane
    if (me == 0) {
      T carry = vec[B - 1];
      for (int j = B - 1; j >= 1; --j) {
        const T a = vec[j - 1];
        T cg, sg, g0, g1;
        MakeGivens(a, carry, &cg, &sg, &g0, &g1);
        const int slot = B - 1 - j;
        chain[2 * slot] = cg;
        chain[2 * slot + 1] = sg;
        T* g = out + 2 * static_cast<int64_t>(gate0 + slot);
        g[0] = g0;
        g[1] = g1;
        T next = Mul(cg, a);
        Fma(next, sg, carry);
        carry = next;
      }
    }
    team.sync();

    // rotate_rows on every column, each lane its own: rows (p, p + 1), p = k + j - 1, j = B - 1 .. 1
    for (int n = me; n < N; n += 32) {
      T bottom = xw[static_cast<int64_t>(B - 1) * N + n];
      for (int j = B - 1; j >= 1; --j) {
        const int slot = B - 1 - j;
        const T cg = chain[2 * slot], sg = chain[2 * slot + 1];
        T* top_row = xw + static_cast<int64_t>(j - 1) * N + n;
        const T top = *top_row;
        T new_top = Mul(cg, top);
        Fma(new_top, sg, bottom);
        const T new_bottom = Sub(Mul(Conj(cg), bottom), Mul(Conj(sg), top));
        top_row[N] = new_bottom;  // row p + 1 is final for this window
        bottom = new_top;         // row p, rotated again by the next j
      }
      xw[n] = bottom;
    }
    team.sync();
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Variant 2 (TrotGivensAngles2, TROT_ANGLES_KERNEL_VARIANT=2, 2026-11-20): the window's extreme eigenvector without a full
// eigendecomposition.
// ---------------------------------------------------------------------------------------------------------------------
// Variant 1 diagonalises every window's Gram matrix completely with JacobiFused although only one eigenvector is used.
// Nsight Compute (job 7510241, YC5x40 U15, 200 walkers): 21.7e9 instructions in one 162 ms launch, ~10 Jacobi sweeps of
// a 25 x 25 matrix per window, one warp per scheduler issuing every 4.7 cycles; at 400 walkers the shared-memory pipe
// saturates (326 ms). Variant 2 takes the LAPACK route for one eigenpair (zhetd2 + dstebz + dstein), all in one warp:
//   1. G = W W^H, upper triangle only (TriIndex), as variant 1 stages it;
//   2. Householder tridiagonalisation, H_j = I - beta_j u_j u_j^H on rows/columns j+1 .. n-1, u_j = x + phase(x_0)|x| e_1
//      (G <- G - u w^H - w u^H, w = beta p - beta^2 (u^H p) u / 2, p = G u): G = Q T Q^H, Q = H_0 H_1 ... H_{n-3};
//   3. T made real by diagonal phases (T' = P^H T P, off-diagonals |e_j|);
//   4. the extreme eigenvalue of T' by multisection (32 lanes, 33 intervals per step, Sturm counts) to rounding;
//   5. its eigenvector by inverse iteration (tridiagonal LU with partial pivoting, two solves) on one lane;
//   6. back to G's basis: P y, then H_0 (H_1 (... H_{n-3} (P y))).
// About (4/3) n^3 + O(n^2) work per window instead of ~10 sweeps x O(n^3) (~30x fewer at n = 25). Where the extreme
// eigenvalue is degenerate (to rounding) inverse iteration returns a vector of its eigenspace, as Jacobi and cuSOLVER do.

// One warp's workspace for variant 2 (factor_kernel.angles_shared_bytes(..., variant=2)), 16-byte aligned, as scalars:
// the staged window (D x kAngleChunk), G and the reflectors U (D x D each), v (D), p and w or the chain (2 D), the
// subdiagonal e (D) and the phases P (D); then 9 D doubles (d, f, f^2, beta, y, and the LU's a, up1, up2, low) and D
// ints (the LU's pivots).
// Variant 3 stores the reflectors above the diagonal of the eliminated rows of G. Pad the row strides to keep
// column reads of G and of the staged window from repeatedly hitting the same shared-memory banks.
__host__ __device__ __forceinline__ size_t Angle2ItemBytes(int D, size_t elem, bool compact = false) {
  const size_t d = static_cast<size_t>(D);
  const size_t staged = d * (kAngleChunk + static_cast<int>(compact));
  const size_t matrices = compact ? d * (d | 1) : 2 * d * d;
  const size_t scalars = staged + matrices + 5 * d;
  return (scalars * elem + 9 * d * sizeof(double) + d * sizeof(int) + 15) / 16 * 16;
}

template <bool kVectorized, typename T>
__device__ __forceinline__ T AngleLoad(const T* src) {
  if constexpr (kVectorized && sizeof(T) == sizeof(Complex)) {
    const double2 value = *reinterpret_cast<const double2*>(src);
    return T{value.x, value.y};
  } else {
    return *src;
  }
}

template <bool kVectorized, typename T>
__device__ __forceinline__ void AngleStore(T* dst, T value) {
  if constexpr (kVectorized && sizeof(T) == sizeof(Complex)) {
    *reinterpret_cast<double2*>(dst) = make_double2(value.re, value.im);
  } else {
    *dst = value;
  }
}

template <typename T>
__device__ __forceinline__ T FromParts(double re, double im);
template <>
__device__ __forceinline__ double FromParts<double>(double re, double) {
  return re;
}
template <>
__device__ __forceinline__ Complex FromParts<Complex>(double re, double im) {
  return Complex{re, im};
}

// (i, j), i <= j, of entry e of the row-major upper triangle (diagonal included) of an n x n matrix; row r starts at
// S(r) = r n - r (r - 1) / 2
__device__ __forceinline__ void TriIndex(int e, int n, int* i, int* j) {
  const double b = 2.0 * n + 1.0;
  int r = static_cast<int>((b - sqrt(b * b - 8.0 * e)) * 0.5);
  r = r < 0 ? 0 : (r > n - 1 ? n - 1 : r);
  while (r > 0 && r * n - r * (r - 1) / 2 > e) --r;
  while (r + 1 < n && (r + 1) * n - (r + 1) * r / 2 <= e) ++r;
  *i = r;
  *j = r + (e - (r * n - r * (r - 1) / 2));
}

// G = W W^H of the window rows xw (B x N, row stride N) into G (row stride D), the upper triangle computed (each entry
// once), the lower one its conjugate, a real diagonal
template <typename T, bool kCompact>
__device__ void GramUpper(const WarpTeam& team, T* Wc, T* G, int D, const T* xw, int B, int N) {
  constexpr int stride = kAngleChunk + static_cast<int>(kCompact);
  const int me = team.rank();
  const int tri = B * (B + 1) / 2;
  for (int e = me; e < B * B; e += 32) Zero(G[(e / B) * D + e % B]);
  for (int c0 = 0; c0 < N; c0 += kAngleChunk) {
    const int cw = N - c0 < kAngleChunk ? N - c0 : kAngleChunk;
    team.sync();  // the previous chunk's products are done with Wc (and G is zeroed)
    for (int e = me; e < B * cw; e += 32) {
      const int i = e / cw, l = e - i * cw;
      AngleStore<kCompact>(Wc + i * stride + l, AngleLoad<kCompact>(xw + static_cast<int64_t>(i) * N + c0 + l));
    }
    team.sync();
    for (int e = me; e < tri; e += 32) {
      int i, j;
      TriIndex(e, B, &i, &j);
      T acc = G[i * D + j];
      for (int l = 0; l < cw; ++l) {
        FmaConj(acc, AngleLoad<kCompact>(Wc + j * stride + l), AngleLoad<kCompact>(Wc + i * stride + l));
      }
      G[i * D + j] = acc;
    }
  }
  team.sync();
  for (int e = me; e < B * B; e += 32) {
    const int i = e / B, j = e - i * B;
    if (i > j) G[i * D + j] = Conj(G[j * D + i]);
    if (i == j) G[i * D + j] = DropImag(G[i * D + j]);
  }
  team.sync();
}

// Householder tridiagonalisation of the Hermitian n x n G (row stride D) in place: on return Re G_jj is T's diagonal,
// esub[j] (j < n - 1) its subdiagonal T_{j+1,j}, U's row j (columns j+1 .. n-1) the reflector u_j and beta[j] its
// 2 / (u^H u) (0: no reflector). p_w: two scratch vectors of workspace_dim scalars each.
template <typename T>
__device__ void Tridiagonalize(const WarpTeam& team, T* G, T* U, T* p_w, T* esub, double* beta, int n, int D,
                              int workspace_dim) {
  const int me = team.rank();
  T* p = p_w;
  T* w = p_w + workspace_dim;
  for (int j = 0; j + 2 < n; ++j) {
    const int m = n - 1 - j;
    const T* col = G + (j + 1) * D + j;  // x_i = col[i * D], i < m
    double part = 0.0;
    for (int i = me; i < m; i += 32) part += Abs2(col[i * D]);
    const double s = sqrt(team.sum(part));
    const T x0 = col[0];
    T* u = U + j * D + j + 1;
    if (!(s > 0.0)) {  // the column is already zero below the subdiagonal (and on it)
      if (me == 0) {
        beta[j] = 0.0;
        Zero(esub[j]);
      }
      team.sync();
      continue;
    }
    const T phi = Phase(x0);
    const double ax0 = sqrt(Abs2(x0));
    for (int i = me; i < m; i += 32) u[i] = i == 0 ? Add(x0, Scale(phi, s)) : col[i * D];
    const double b = 1.0 / (s * (s + ax0));  // 2 / (u^H u), u^H u = 2 s (s + |x0|)
    team.sync();
    for (int i = me; i < m; i += 32) {  // p = A u, A = G[j+1:, j+1:]
      T acc;
      Zero(acc);
      const T* row = G + (j + 1 + i) * D + j + 1;
      for (int k = 0; k < m; ++k) Fma(acc, row[k], u[k]);
      p[i] = acc;
    }
    double kp = 0.0;  // u^H A u (real)
    for (int i = me; i < m; i += 32) kp += Real(Mul(Conj(u[i]), p[i]));
    const double c2 = 0.5 * b * b * team.sum(kp);
    for (int i = me; i < m; i += 32) w[i] = Sub(Scale(p[i], b), Scale(u[i], c2));
    team.sync();
    for (int e = me; e < m * m; e += 32) {  // A <- A - u w^H - w u^H
      const int i = e / m, k = e - i * m;
      T* g = G + (j + 1 + i) * D + j + 1 + k;
      *g = Sub(*g, Add(Mul(u[i], Conj(w[k])), Mul(w[i], Conj(u[k]))));
    }
    if (me == 0) {
      beta[j] = b;
      esub[j] = Scale(phi, -s);  // H x = -phase(x0) |x| e_1
    }
    team.sync();
  }
  if (me == 0 && n >= 2) esub[n - 2] = G[(n - 1) * D + n - 2];
  team.sync();
}

// the number of eigenvalues below x of the real symmetric tridiagonal (d, off-diagonals f, f2 = f^2) (LAPACK dstebz's
// Sturm count, pivots below pivmin replaced by -pivmin)
__device__ __forceinline__ int SturmCount(const double* d, const double* f2, int n, double x, double pivmin) {
  double q = d[0] - x;
  if (fabs(q) < pivmin) q = -pivmin;
  int count = q < 0.0 ? 1 : 0;
  for (int i = 1; i < n; ++i) {
    q = d[i] - x - f2[i - 1] / q;
    if (fabs(q) < pivmin) q = -pivmin;
    if (q < 0.0) ++count;
  }
  return count;
}

// One window by variant 2: G (formed), its extreme eigenvector into vec (B entries, unit norm). All lanes.
template <typename T>
__device__ void ExtremeVector2(const WarpTeam& team, T* G, T* U, T* vec, T* p_w, T* esub, T* phs, double* dv, double* fv,
                               double* f2, double* beta, double* y, double* la, double* up1, double* up2, double* low,
                               int* piv, int n, int D, int workspace_dim, bool occupied) {
  const int me = team.rank();
  Tridiagonalize(team, G, U, p_w, esub, beta, n, D, workspace_dim);
  if (me == 0) {  // the real tridiagonal T' = P^H T P: P_{j+1} = P_j e_j / |e_j|, off-diagonals |e_j|
    T ph = One(G[0]);
    phs[0] = ph;
    for (int j = 0; j < n; ++j) dv[j] = Real(G[j * D + j]);
    for (int j = 0; j + 1 < n; ++j) {
      const double a = sqrt(Abs2(esub[j]));
      fv[j] = a;
      f2[j] = a * a;
      if (a > 0.0) ph = Mul(ph, Scale(esub[j], 1.0 / a));
      phs[j + 1] = ph;
    }
  }
  team.sync();

  // the extreme eigenvalue: the smallest x with (eigenvalues < x) >= target, by multisection on 32 lanes
  double lo = HUGE_VAL, hi = -HUGE_VAL, maxf2 = 0.0;
  for (int i = 0; i < n; ++i) {
    const double r = (i > 0 ? fv[i - 1] : 0.0) + (i + 1 < n ? fv[i] : 0.0);
    lo = fmin(lo, dv[i] - r);
    hi = fmax(hi, dv[i] + r);
    if (i + 1 < n) maxf2 = fmax(maxf2, f2[i]);
  }
  const double scale = fmax(fabs(lo), fabs(hi));
  lo -= 4.0 * DBL_EPSILON * scale + DBL_MIN;
  hi += 4.0 * DBL_EPSILON * scale + DBL_MIN;
  const double pivmin = DBL_MIN * fmax(1.0, maxf2);
  const int target = occupied ? n : 1;
  for (int it = 0; it < 64; ++it) {
    const double width = hi - lo;
    if (!(width > 2.0 * DBL_EPSILON * fmax(fabs(lo), fabs(hi)) + DBL_MIN)) break;
    const double x = lo + width * ((me + 1) / 33.0);
    const unsigned mask = __ballot_sync(0xffffffffu, SturmCount(dv, f2, n, x, pivmin) >= target);
    double nlo, nhi;
    if (mask == 0u) {
      nlo = lo + width * (32 / 33.0);
      nhi = hi;
    } else {
      const int l = __ffs(mask) - 1;
      nhi = lo + width * ((l + 1) / 33.0);
      nlo = l == 0 ? lo : lo + width * (l / 33.0);
    }
    if (nlo == lo && nhi == hi) break;
    lo = nlo;
    hi = nhi;
  }
  const double lambda = 0.5 * (lo + hi);

  if (me == 0) {  // inverse iteration on T' - lambda: LU with partial pivoting (as LAPACK dlagtf), two solves
    const double pert = 4.0 * DBL_EPSILON * fmax(fabs(lambda), scale) + DBL_MIN;
    for (int i = 0; i < n; ++i) la[i] = dv[i] - lambda;
    for (int i = 0; i + 1 < n; ++i) {
      up1[i] = fv[i];
      low[i] = fv[i];
      up2[i] = 0.0;
    }
    for (int i = 0; i + 1 < n; ++i) {
      if (fabs(la[i]) >= fabs(low[i])) {
        piv[i] = 0;
        if (fabs(la[i]) < pert) la[i] = la[i] < 0.0 ? -pert : pert;
        const double mult = low[i] / la[i];
        low[i] = mult;
        la[i + 1] -= mult * up1[i];
      } else {  // swap rows i and i + 1
        piv[i] = 1;
        const double mult = la[i] / low[i];
        la[i] = low[i];
        const double old = la[i + 1];
        la[i + 1] = up1[i] - mult * old;
        if (i + 2 < n) {
          up2[i] = up1[i + 1];
          up1[i + 1] = -mult * up1[i + 1];
        }
        up1[i] = old;
        low[i] = mult;
      }
    }
    if (fabs(la[n - 1]) < pert) la[n - 1] = la[n - 1] < 0.0 ? -pert : pert;
    for (int i = 0; i < n; ++i) y[i] = 1.0 + 0.5 * sin(1.0 + i);  // a generic start
    for (int iter = 0; iter < 2; ++iter) {
      for (int i = 0; i + 1 < n; ++i) {
        if (piv[i]) {
          const double t = y[i];
          y[i] = y[i + 1];
          y[i + 1] = t;
        }
        y[i + 1] -= low[i] * y[i];
      }
      y[n - 1] /= la[n - 1];
      if (n >= 2) y[n - 2] = (y[n - 2] - up1[n - 2] * y[n - 1]) / la[n - 2];
      for (int i = n - 3; i >= 0; --i) y[i] = (y[i] - up1[i] * y[i + 1] - up2[i] * y[i + 2]) / la[i];
      double norm = 0.0;
      for (int i = 0; i < n; ++i) norm += y[i] * y[i];
      norm = sqrt(norm);
      const double inv = norm > 0.0 ? 1.0 / norm : 1.0;
      for (int i = 0; i < n; ++i) y[i] *= inv;
    }
  }
  team.sync();
  for (int i = me; i < n; i += 32) vec[i] = Scale(phs[i], y[i]);  // T's eigenvector P y
  team.sync();
  for (int j = n - 3; j >= 0; --j) {  // G's: H_0 (H_1 (... H_{n-3} (P y))), H z = z - beta u (u^H z)
    if (beta[j] == 0.0) continue;
    const int m = n - 1 - j;
    const T* u = U + j * D + j + 1;
    T* z = vec + j + 1;
    double re = 0.0, im = 0.0;
    for (int i = me; i < m; i += 32) AlignTerm(u[i], z[i], &re, &im);  // conj(u) z
    re = team.sum(re);
    im = team.sum(im);
    const T t = FromParts<T>(beta[j] * re, beta[j] * im);
    for (int i = me; i < m; i += 32) z[i] = Sub(z[i], Mul(u[i], t));
    team.sync();
  }
}

// align_mode, the rotations' chain (lane 0) and rotate_rows on every column.
template <typename T, bool kCompact>
__device__ void FinishWindow(const WarpTeam& team, T* vec, T* chain, T* xw, T* out, const T* refs, int ref0, int gate0,
                             int B, int N) {
  const int me = team.rank();
  double re = 0.0, im = 0.0;
  for (int i = me; i < B; i += 32) AlignTerm(AngleLoad<kCompact>(refs + ref0 + i), vec[i], &re, &im);
  re = team.sum(re);
  im = team.sum(im);
  for (int i = me; i < B; i += 32) vec[i] = Align(vec[i], re, im);
  team.sync();
  if (me == 0) {
    T carry = vec[B - 1];
    for (int j = B - 1; j >= 1; --j) {
      const T a = vec[j - 1];
      T cg, sg, g0, g1;
      MakeGivens(a, carry, &cg, &sg, &g0, &g1);
      const int slot = B - 1 - j;
      chain[2 * slot] = cg;
      chain[2 * slot + 1] = sg;
      T* g = out + 2 * static_cast<int64_t>(gate0 + slot);
      g[0] = g0;
      g[1] = g1;
      T next = Mul(cg, a);
      Fma(next, sg, carry);
      carry = next;
    }
  }
  team.sync();
  for (int n = me; n < N; n += 32) {
    T bottom = AngleLoad<kCompact>(xw + static_cast<int64_t>(B - 1) * N + n);
    for (int j = B - 1; j >= 1; --j) {
      const int slot = B - 1 - j;
      const T cg = chain[2 * slot], sg = chain[2 * slot + 1];
      T* top_row = xw + static_cast<int64_t>(j - 1) * N + n;
      const T top = AngleLoad<kCompact>(top_row);
      T new_top = Mul(cg, top);
      Fma(new_top, sg, bottom);
      const T new_bottom = Sub(Mul(Conj(cg), bottom), Mul(Conj(sg), top));
      AngleStore<kCompact>(top_row + N, new_bottom);
      bottom = new_top;
    }
    AngleStore<kCompact>(xw + n, bottom);
  }
  team.sync();
}

// Variants 2 and 3 use the same eigensolver and arithmetic. Only the workspace and complex memory accesses differ.
template <typename T, bool kCompact = false>
__global__ void GivensAngles2(const T* __restrict__ C, const T* __restrict__ refs_all, T* __restrict__ gates,
                              T* __restrict__ rows, AngleTables tb, int64_t items, int warps_per_block,
                              int item_bytes) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int64_t item = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
  if (warp >= warps_per_block || item >= items) return;  // the whole warp: no __syncthreads below
  WarpTeam team;
  const int me = team.rank();
  const int D = tb.D, N = tb.N;
  const int sigma = static_cast<int>(item % tb.spins);
  constexpr int window_stride = kAngleChunk + static_cast<int>(kCompact);
  const int matrix_stride = kCompact ? (D | 1) : D;
  T* Wc = reinterpret_cast<T*>(shared_raw + static_cast<size_t>(warp) * item_bytes);
  T* G = Wc + D * window_stride;
  // At step j, Tridiagonalize reads the lower column and updates the trailing matrix. The upper row holds u_j
  // from then on. The diagonal and the last lower subdiagonal are still available to ExtremeVector2.
  T* U = kCompact ? G : G + D * matrix_stride;
  T* vec = U + D * matrix_stride;
  T* p_w = vec + D;             // (2 D): p and w, then the rotations' chain
  T* esub = p_w + 2 * D;        // (D)
  T* phs = esub + D;            // (D)
  double* dv = reinterpret_cast<double*>(phs + D);
  double* fv = dv + D;
  double* f2 = fv + D;
  double* beta = f2 + D;
  double* y = beta + D;
  double* la = y + D;
  double* up1 = la + D;
  double* up2 = up1 + D;
  double* low = up2 + D;
  int* piv = reinterpret_cast<int*>(low + D);

  const int64_t LN = static_cast<int64_t>(tb.L) * N;
  const T* c = C + item * LN;
  T* x = rows + item * LN;
  T* out = gates + item * 2 * static_cast<int64_t>(tb.n_gates);
  const T* refs = refs_all + static_cast<int64_t>(sigma) * tb.n_refs;
  for (int64_t e = me; e < LN; e += 32) AngleStore<kCompact>(x + e, AngleLoad<kCompact>(c + e));
  team.sync();
  for (int b = 0; b < tb.n_blocks; ++b) {
    const int32_t* blk = tb.blocks + 4 * b;
    const int k = blk[0], B = blk[1], ref0 = blk[2], gate0 = blk[3];
    if (B < 2 || B > D || k < 0 || k + B > tb.L || ref0 < 0 || ref0 + B > tb.n_refs || gate0 < 0 ||
        gate0 + B - 1 > tb.n_gates) {
      continue;  // a bad table row (a host bug): its gates stay zero
    }
    const bool occupied = tb.occupied[sigma * tb.n_blocks + b] != 0;
    T* xw = x + static_cast<int64_t>(k) * N;
    GramUpper<T, kCompact>(team, Wc, G, matrix_stride, xw, B, N);
    // The vectors in the workspace are D entries apart, independently of the matrices' padded row stride.
    ExtremeVector2(team, G, U, vec, p_w, esub, phs, dv, fv, f2, beta, y, la, up1, up2, low, piv, B, matrix_stride,
                   D, occupied);
    FinishWindow<T, kCompact>(team, vec, p_w, xw, out, refs, ref0, gate0, B, N);
  }
}

// Dynamic shared memory available to each angles kernel: [variant - 1][double, complex].
int opted_angles[3][2] = {{48 * 1024, 48 * 1024}, {48 * 1024, 48 * 1024}, {48 * 1024, 48 * 1024}};

template <typename T, int kVariant>
ffi::Error LaunchAngles(cudaStream_t stream, const T* cp, const T* refs, T* gp, T* rp, const AngleTables& tb,
                        int64_t items, int64_t warps_per_block, size_t gates_bytes) {
  cudaError_t error = cudaMemsetAsync(gp, 0, gates_bytes, stream);
  if (error != cudaSuccess) return CudaError(error, "zeroing the gates");
  if (items == 0) return ffi::Error::Success();
  using KernelFn = void (*)(const T*, const T*, T*, T*, AngleTables, int64_t, int, int);
  KernelFn kernel = GivensAngles<T>;
  if constexpr (kVariant >= 2) kernel = GivensAngles2<T, kVariant == 3>;
  const size_t item = kVariant >= 2 ? Angle2ItemBytes(tb.D, sizeof(T), kVariant == 3) : AngleItemBytes(tb.D, sizeof(T));
  const int limit = OptInLimit(kernel);
  if (item > static_cast<size_t>(limit)) {
    return Invalid("givens_angles: windows of " + std::to_string(tb.D) + " rows need " + std::to_string(item) +
                   " bytes of shared memory");
  }
  const size_t budget = static_cast<size_t>(limit < kAngleSmem ? limit : kAngleSmem);
  int wpb = warps_per_block < 1 ? 1 : (warps_per_block > 8 ? 8 : static_cast<int>(warps_per_block));
  while (wpb > 1 && static_cast<size_t>(wpb) * item > budget) --wpb;
  const size_t bytes = static_cast<size_t>(wpb) * item;
  error = OptIn(kernel, static_cast<int>(bytes), &opted_angles[kVariant - 1][sizeof(T) == sizeof(Complex) ? 1 : 0]);
  if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit (angles)");
  const int64_t blocks = (items + wpb - 1) / wpb;
  if (blocks > 2147483647LL) return Invalid("too many thread blocks for one launch (angles)");
  kernel<<<static_cast<unsigned>(blocks), 32 * wpb, bytes, stream>>>(cp, refs, gp, rp, tb, items, wpb,
                                                                     static_cast<int>(item));
  error = cudaGetLastError();
  if (error != cudaSuccess) return CudaError(error, "launching the angles kernel");
  return ffi::Error::Success();
}

ffi::Error GivensAnglesCommon(cudaStream_t stream, ffi::AnyBuffer c, ffi::AnyBuffer blocks, ffi::AnyBuffer occupied,
                              ffi::AnyBuffer refs, ffi::Result<ffi::AnyBuffer> gates, ffi::Result<ffi::AnyBuffer> rows,
                              int64_t max_b, int64_t max_sweeps, double tol, int64_t warps_per_block, int variant) {
  const ffi::DataType type = c.element_type();
  if (type != ffi::DataType::F64 && type != ffi::DataType::C128) return Invalid("angles: C must be float64 or complex128");
  if (refs.element_type() != type || gates->element_type() != type || rows->element_type() != type) {
    return Invalid("angles: refs, gates and rows must have C's dtype");
  }
  if (blocks.element_type() != ffi::DataType::S32 || occupied.element_type() != ffi::DataType::S32) {
    return Invalid("angles: blocks and occupied must be int32");
  }
  const auto cd = c.dimensions(), gd = gates->dimensions(), rd = rows->dimensions();
  if (cd.size() < 3 || gd.size() != cd.size() || rd.size() != cd.size()) return Invalid("angles: C, gates, rows ranks");
  const size_t lead = cd.size() - 3;
  int64_t batch = 1;
  for (size_t d = 0; d < lead; ++d) {
    if (gd[d] != cd[d]) return Invalid("angles: gates' batch dimensions differ from C's");
    batch *= cd[d];
  }
  for (size_t d = 0; d < cd.size(); ++d) {
    if (rd[d] != cd[d]) return Invalid("angles: rows must have C's shape");
  }
  AngleTables tb{};
  tb.spins = static_cast<int>(cd[lead]);
  tb.L = static_cast<int>(cd[lead + 1]);
  tb.N = static_cast<int>(cd[lead + 2]);
  if (tb.spins < 1 || gd[lead] != tb.spins || gd[lead + 2] != 2) return Invalid("angles: gates must be (spins, n_gates, 2)");
  tb.n_gates = static_cast<int>(gd[lead + 1]);
  if (blocks.element_count() % 4 != 0) return Invalid("angles: blocks must be (n_blocks, 4)");
  tb.n_blocks = static_cast<int>(blocks.element_count() / 4);
  if (static_cast<int64_t>(occupied.element_count()) != static_cast<int64_t>(tb.spins) * tb.n_blocks) {
    return Invalid("angles: occupied must be (spins, n_blocks)");
  }
  if (refs.element_count() % tb.spins != 0) return Invalid("angles: refs must be (spins, n_refs)");
  tb.n_refs = static_cast<int>(refs.element_count() / tb.spins);
  if (max_b < 2 || max_b > 128) return Invalid("angles: max_b must be in [2, 128]");
  if (max_sweeps < 1) return Invalid("angles: max_sweeps must be positive");
  tb.D = static_cast<int>(max_b);
  tb.max_sweeps = static_cast<int>(max_sweeps);
  tb.tol = tol > 0.0 ? tol : 1e-15;
  tb.blocks = static_cast<const int32_t*>(blocks.untyped_data());
  tb.occupied = static_cast<const int32_t*>(occupied.untyped_data());
  const int64_t items = batch * tb.spins;
  if (type == ffi::DataType::C128) {
    const Complex* cp = static_cast<const Complex*>(c.untyped_data());
    const Complex* rf = static_cast<const Complex*>(refs.untyped_data());
    Complex* gp = static_cast<Complex*>(gates->untyped_data());
    Complex* rp = static_cast<Complex*>(rows->untyped_data());
    if (variant == 3) {
      return LaunchAngles<Complex, 3>(stream, cp, rf, gp, rp, tb, items, warps_per_block, gates->size_bytes());
    }
    return variant == 2 ? LaunchAngles<Complex, 2>(stream, cp, rf, gp, rp, tb, items, warps_per_block, gates->size_bytes())
                        : LaunchAngles<Complex, 1>(stream, cp, rf, gp, rp, tb, items, warps_per_block, gates->size_bytes());
  }
  const double* cp = static_cast<const double*>(c.untyped_data());
  const double* rf = static_cast<const double*>(refs.untyped_data());
  double* gp = static_cast<double*>(gates->untyped_data());
  double* rp = static_cast<double*>(rows->untyped_data());
  if (variant == 3) {
    return LaunchAngles<double, 3>(stream, cp, rf, gp, rp, tb, items, warps_per_block, gates->size_bytes());
  }
  return variant == 2 ? LaunchAngles<double, 2>(stream, cp, rf, gp, rp, tb, items, warps_per_block, gates->size_bytes())
                      : LaunchAngles<double, 1>(stream, cp, rf, gp, rp, tb, items, warps_per_block, gates->size_bytes());
}

ffi::Error GivensAnglesImpl(cudaStream_t stream, ffi::AnyBuffer c, ffi::AnyBuffer blocks, ffi::AnyBuffer occupied,
                            ffi::AnyBuffer refs, ffi::Result<ffi::AnyBuffer> gates, ffi::Result<ffi::AnyBuffer> rows,
                            int64_t max_b, int64_t max_sweeps, double tol, int64_t warps_per_block) {
  return GivensAnglesCommon(stream, c, blocks, occupied, refs, gates, rows, max_b, max_sweeps, tol, warps_per_block, 1);
}

ffi::Error GivensAngles2Impl(cudaStream_t stream, ffi::AnyBuffer c, ffi::AnyBuffer blocks, ffi::AnyBuffer occupied,
                             ffi::AnyBuffer refs, ffi::Result<ffi::AnyBuffer> gates, ffi::Result<ffi::AnyBuffer> rows,
                             int64_t max_b, int64_t max_sweeps, double tol, int64_t warps_per_block) {
  return GivensAnglesCommon(stream, c, blocks, occupied, refs, gates, rows, max_b, max_sweeps, tol, warps_per_block, 2);
}

ffi::Error GivensAngles3Impl(cudaStream_t stream, ffi::AnyBuffer c, ffi::AnyBuffer blocks, ffi::AnyBuffer occupied,
                             ffi::AnyBuffer refs, ffi::Result<ffi::AnyBuffer> gates, ffi::Result<ffi::AnyBuffer> rows,
                             int64_t max_b, int64_t max_sweeps, double tol, int64_t warps_per_block) {
  return GivensAnglesCommon(stream, c, blocks, occupied, refs, gates, rows, max_b, max_sweeps, tol, warps_per_block, 3);
}

cudaError_t InitAngles() {
  cudaError_t error = OptIn(GivensAngles<Complex>, OptInLimit(GivensAngles<Complex>), &opted_angles[0][1]);
  if (error == cudaSuccess) error = OptIn(GivensAngles<double>, OptInLimit(GivensAngles<double>), &opted_angles[0][0]);
  if (error == cudaSuccess) error = OptIn(GivensAngles2<Complex>, OptInLimit(GivensAngles2<Complex>), &opted_angles[1][1]);
  if (error == cudaSuccess) error = OptIn(GivensAngles2<double>, OptInLimit(GivensAngles2<double>), &opted_angles[1][0]);
  if (error == cudaSuccess) {
    error = OptIn(GivensAngles2<Complex, true>, OptInLimit(GivensAngles2<Complex, true>), &opted_angles[2][1]);
  }
  if (error == cudaSuccess) {
    error = OptIn(GivensAngles2<double, true>, OptInLimit(GivensAngles2<double, true>), &opted_angles[2][0]);
  }
  return error;
}

}  // namespace

// Called once from Python (factor_kernel._register) before any jit: the whole opt-in shared memory for every kernel,
// outside any CUDA graph capture. Returns 0 or the CUDA error code.
namespace {
template <bool kFused>
cudaError_t InitVariant(int base) {
  cudaError_t error = OptIn(FactorWarps<Complex, kFused>, OptInLimit(FactorWarps<Complex, kFused>), &opted[base]);
  if (error == cudaSuccess) {
    error = OptIn(FactorBlocks<Complex, kFused>, OptInLimit(FactorBlocks<Complex, kFused>), &opted[base + 1]);
  }
  if (error == cudaSuccess) {
    error = OptIn(FactorWarps<double, kFused>, OptInLimit(FactorWarps<double, kFused>), &opted[base + 2]);
  }
  if (error == cudaSuccess) {
    error = OptIn(FactorBlocks<double, kFused>, OptInLimit(FactorBlocks<double, kFused>), &opted[base + 3]);
  }
  return error;
}
}  // namespace
namespace {
template <typename T>
cudaError_t InitTeams() {
  const int k = sizeof(T) == sizeof(Complex) ? 1 : 0;
  cudaError_t error = OptIn(FactorTeams<T, true, 8>, OptInLimit(FactorTeams<T, true, 8>), &opted_teams[k][0]);
  if (error == cudaSuccess) {
    error = OptIn(FactorTeams<T, true, 16>, OptInLimit(FactorTeams<T, true, 16>), &opted_teams[k][1]);
  }
  if (error == cudaSuccess) {
    error = OptIn(FactorTeams<T, true, 32>, OptInLimit(FactorTeams<T, true, 32>), &opted_teams[k][2]);
  }
  return error;
}
}  // namespace


extern "C" int TrotFactorOpInit() {
  cudaError_t error = InitVariant<false>(0);
  if (error == cudaSuccess) error = InitVariant<true>(4);
  if (error == cudaSuccess) error = InitTeams<Complex>();
  if (error == cudaSuccess) error = InitTeams<double>();
  if (error == cudaSuccess) error = InitAngles();  // 2026-11-20: TrotGivensAngles
  return static_cast<int>(error);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotFactorOp, FactorOpImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // M
                                  .Arg<ffi::AnyBuffer>()  // jobs
                                  .Arg<ffi::AnyBuffer>()  // index
                                  .Ret<ffi::AnyBuffer>()  // Q
                                  .Ret<ffi::AnyBuffer>()  // R
                                  .Attr<int64_t>("max_dim")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("warp_max_dim")
                                  .Attr<int64_t>("warps_per_block"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 2 (TROT_FACTOR_KERNEL_VARIANT=2, 2026-11-13): the same op with JacobiFused (one pass per Jacobi round).
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotFactorOp2, FactorOp2Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // M
                                  .Arg<ffi::AnyBuffer>()  // jobs
                                  .Arg<ffi::AnyBuffer>()  // index
                                  .Ret<ffi::AnyBuffer>()  // Q
                                  .Ret<ffi::AnyBuffer>()  // R
                                  .Attr<int64_t>("max_dim")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("warp_max_dim")
                                  .Attr<int64_t>("warps_per_block"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 3 (TROT_FACTOR_KERNEL_VARIANT=3, 2026-11-16): variant 2 with teams of 8 / 16 / 32 lanes per sector (FactorTeams)
// for the sectors that fit a warp; the same inputs, outputs and attributes.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotFactorOp3, FactorOp3Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // M
                                  .Arg<ffi::AnyBuffer>()  // jobs
                                  .Arg<ffi::AnyBuffer>()  // index
                                  .Ret<ffi::AnyBuffer>()  // Q
                                  .Ret<ffi::AnyBuffer>()  // R
                                  .Attr<int64_t>("max_dim")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("warp_max_dim")
                                  .Attr<int64_t>("warps_per_block"),
                              {ffi::Traits::kCmdBufferCompatible});

// The Givens angles of the conversion (2026-11-20, TROT_ANGLES_KERNEL=1): trot.gmps.factor_kernel.givens_angles.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotGivensAngles, GivensAnglesImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // C
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Arg<ffi::AnyBuffer>()  // occupied
                                  .Arg<ffi::AnyBuffer>()  // refs
                                  .Ret<ffi::AnyBuffer>()  // gates
                                  .Ret<ffi::AnyBuffer>()  // rows
                                  .Attr<int64_t>("max_b")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("warps_per_block"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 2 of the Givens angles (2026-11-20, TROT_ANGLES_KERNEL_VARIANT=2): tridiagonalisation, multisection and
// inverse iteration for each window's one eigenvector; the same inputs, outputs and attributes (max_sweeps, tol unused).
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotGivensAngles2, GivensAngles2Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // C
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Arg<ffi::AnyBuffer>()  // occupied
                                  .Arg<ffi::AnyBuffer>()  // refs
                                  .Ret<ffi::AnyBuffer>()  // gates
                                  .Ret<ffi::AnyBuffer>()  // rows
                                  .Attr<int64_t>("max_b")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("warps_per_block"),
                              {ffi::Traits::kCmdBufferCompatible});

// Variant 3 uses the same eigensolver with compact shared memory and one warp per block.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotGivensAngles3, GivensAngles3Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // C
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Arg<ffi::AnyBuffer>()  // occupied
                                  .Arg<ffi::AnyBuffer>()  // refs
                                  .Ret<ffi::AnyBuffer>()  // gates
                                  .Ret<ffi::AnyBuffer>()  // rows
                                  .Attr<int64_t>("max_b")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("warps_per_block"),
                              {ffi::Traits::kCmdBufferCompatible});
