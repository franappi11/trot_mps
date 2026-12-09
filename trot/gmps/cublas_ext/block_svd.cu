// Batched one-sided Jacobi SVD of small square blocks, one thread block per matrix with the matrix in shared memory:
// an XLA FFI custom call (trot.gmps.sector_svd.kernel_svd, block_solver "kernel"), the sector blocks of the dense walker
// conversion (trot.gmps.sector_svd, notes/sector_svd_plan.md stage 2) above the 32 x 32 that cuSOLVER batches.
//
// Inputs (row-major, any leading batch dimensions, all of the same total batch n):
//   blocks  (..., B, B) float64   the matrices; entries at or beyond a matrix's sizes must be zero
//   sizes   (..., 2) int32        each matrix's rows m and columns k (m, k <= B): the work runs on those only
// Attributes: tol (float64), the rotation threshold |a_p . a_q| > tol |a_p| |a_q| (0: B times the double epsilon);
//   max_sweeps (int64); with_v (int64, 0 or 1), whether to accumulate V.
// Outputs: U (..., B, B) the final columns over their norms (a zero column for a zero norm), s (..., B) the norms,
//   Vt (..., B, B) V^T with A = U diag(s) V^T (the identity when with_v is 0). The singular values come in no order.
//
// Per matrix: A is loaded transposed into shared memory (columns contiguous), V lives in the Vt output itself (column j
// of V is row j of Vt: contiguous too). A sweep is k' - 1 steps (k' = k rounded up to even) of the round-robin
// (circle) schedule, k' / 2 disjoint column pairs per step from index arithmetic (no data moves), one warp per pair:
// the three dot products by warp shuffles, then the rotation in place; __syncthreads between steps. A matrix stops when
// a sweep rotates no pair (each matrix on its own: no global test), or after max_sweeps. Global memory is read once
// and written once (plus V's rotations, which stay in L2 at these sizes). Shared memory: B * (B + 1) doubles, up to
// 129 KB at B = 128 (opted in above 48 KB, within the H100's 227 KB and the A100's 163 KB).
//
// Build: build.sh (nvcc, the FFI headers of the installed jaxlib), into libtrot_block_svd.so.

#include <cmath>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlock = 128;

__device__ inline double WarpSum(double x) {
  for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
  return x;
}

__global__ void BlockJacobi(const double* __restrict__ A, const int32_t* __restrict__ sizes, int B, double tol,
                            int max_sweeps, int with_v, double* __restrict__ U, double* __restrict__ S,
                            double* __restrict__ Vt) {
  extern __shared__ double shared[];
  double* sA = shared;           // B x B, column j at sA + j * B
  double* norms = shared + B * B;  // B
  __shared__ int rotated;

  const int64_t matrix = blockIdx.x;
  const int64_t BB = static_cast<int64_t>(B) * B;
  const double* a = A + matrix * BB;
  double* u = U + matrix * BB;
  double* vt = Vt + matrix * BB;
  double* s = S + matrix * B;
  int m = sizes[2 * matrix], k = sizes[2 * matrix + 1];
  m = m < 0 ? 0 : (m > B ? B : m);
  k = k < 0 ? 0 : (k > B ? B : k);

  for (int64_t index = threadIdx.x; index < BB; index += blockDim.x) {
    const int64_t i = index / B, j = index - i * B;
    sA[j * B + i] = a[index];
    vt[index] = i == j ? 1.0 : 0.0;
  }
  __syncthreads();

  const int n = k + (k & 1);  // an even number of columns: a zero column pads an odd k
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  if (n >= 2 && m > 0) {
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
      if (threadIdx.x == 0) rotated = 0;
      __syncthreads();
      for (int r = 0; r < n - 1; ++r) {
        for (int pair = warp; pair < n / 2; pair += warps) {
          int p, q;  // the circle method: column n - 1 fixed, the others on a circle of n - 1
          if (pair == 0) {
            p = n - 1;
            q = r;
          } else {
            p = (r + pair) % (n - 1);
            q = (r - pair + n - 1) % (n - 1);
          }
          double* cp = sA + p * B;
          double* cq = sA + q * B;
          double alpha = 0.0, beta = 0.0, gamma = 0.0;
          for (int i = lane; i < m; i += 32) {
            const double x = cp[i], y = cq[i];
            alpha += x * x;
            beta += y * y;
            gamma += x * y;
          }
          alpha = WarpSum(alpha);
          beta = WarpSum(beta);
          gamma = WarpSum(gamma);
          const double scale = sqrt(alpha) * sqrt(beta);  // not sqrt(alpha beta): that underflows for tiny columns
          if (scale > 0.0 && fabs(gamma) > tol * scale) {
            const double zeta = (beta - alpha) / (2.0 * gamma);
            const double t = (zeta >= 0.0 ? 1.0 : -1.0) / (fabs(zeta) + hypot(1.0, zeta));
            const double c = 1.0 / sqrt(1.0 + t * t), sn = c * t;
            for (int i = lane; i < m; i += 32) {
              const double x = cp[i], y = cq[i];
              cp[i] = c * x - sn * y;
              cq[i] = sn * x + c * y;
            }
            if (with_v) {
              double* vp = vt + static_cast<int64_t>(p) * B;
              double* vq = vt + static_cast<int64_t>(q) * B;
              for (int i = lane; i < n; i += 32) {
                const double x = vp[i], y = vq[i];
                vp[i] = c * x - sn * y;
                vq[i] = sn * x + c * y;
              }
            }
            if (lane == 0) rotated = 1;
          }
        }
        __syncthreads();
      }
      const bool done = rotated == 0;
      __syncthreads();  // every thread has read the flag before thread 0 resets it
      if (done) break;
    }
  }

  for (int j = threadIdx.x; j < B; j += blockDim.x) {
    double norm2 = 0.0;
    for (int i = 0; i < m; ++i) norm2 += sA[j * B + i] * sA[j * B + i];
    norms[j] = sqrt(norm2);
    s[j] = norms[j];
  }
  __syncthreads();
  for (int64_t index = threadIdx.x; index < BB; index += blockDim.x) {
    const int64_t i = index / B, j = index - i * B;
    const double norm = norms[j];
    u[index] = norm > 0.0 ? sA[j * B + i] / norm : 0.0;
  }
}

ffi::Error CudaError(cudaError_t error, const std::string& what) {
  return ffi::Error::Internal("block_svd: " + what + ": " + cudaGetErrorString(error));
}

ffi::Error BlockSvdImpl(cudaStream_t stream, ffi::AnyBuffer blocks, ffi::AnyBuffer sizes,
                        ffi::Result<ffi::AnyBuffer> u_out, ffi::Result<ffi::AnyBuffer> s_out,
                        ffi::Result<ffi::AnyBuffer> vt_out, double tol, int64_t max_sweeps, int64_t with_v) {
  if (blocks.element_type() != ffi::DataType::F64 || u_out->element_type() != ffi::DataType::F64 ||
      s_out->element_type() != ffi::DataType::F64 || vt_out->element_type() != ffi::DataType::F64 ||
      sizes.element_type() != ffi::DataType::S32) {
    return ffi::Error::InvalidArgument("block_svd: blocks, U, s, Vt must be float64 and sizes int32");
  }
  const auto dims = blocks.dimensions();
  if (dims.size() < 2 || dims[dims.size() - 1] != dims[dims.size() - 2]) {
    return ffi::Error::InvalidArgument("block_svd: the blocks must be square matrices");
  }
  const int64_t B = dims[dims.size() - 1];
  if (B < 1 || B > kMaxBlock) {
    return ffi::Error::InvalidArgument("block_svd: block size " + std::to_string(B) + " outside 1.." +
                                       std::to_string(kMaxBlock));
  }
  int64_t n = 1;
  for (size_t d = 0; d + 2 < dims.size(); ++d) n *= dims[d];
  if (static_cast<int64_t>(sizes.element_count()) != 2 * n || static_cast<int64_t>(u_out->element_count()) != n * B * B ||
      static_cast<int64_t>(s_out->element_count()) != n * B || static_cast<int64_t>(vt_out->element_count()) != n * B * B) {
    return ffi::Error::InvalidArgument("block_svd: sizes, U, s or Vt do not match the blocks' batch");
  }
  if (n == 0) return ffi::Error::Success();
  const double threshold = tol > 0.0 ? tol : static_cast<double>(B) * 2.220446049250313e-16;
  const size_t shared = static_cast<size_t>(B) * (B + 1) * sizeof(double);
  static int opted = 0;  // the dynamic shared memory above 48 KB, once per process (the largest block size seen)
  if (shared > 48 * 1024 && static_cast<int>(shared) > opted) {
    const cudaError_t error = cudaFuncSetAttribute(BlockJacobi, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   static_cast<int>(shared));
    if (error != cudaSuccess) return CudaError(error, "raising the shared memory limit");
    opted = static_cast<int>(shared);
  }
  if (n > 2147483647LL) return ffi::Error::InvalidArgument("block_svd: too many matrices for one launch");
  BlockJacobi<<<static_cast<unsigned>(n), kThreads, shared, stream>>>(
      static_cast<const double*>(blocks.untyped_data()), static_cast<const int32_t*>(sizes.untyped_data()),
      static_cast<int>(B), threshold, static_cast<int>(max_sweeps), static_cast<int>(with_v != 0),
      static_cast<double*>(u_out->untyped_data()), static_cast<double*>(s_out->untyped_data()),
      static_cast<double*>(vt_out->untyped_data()));
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) return CudaError(error, "launching the Jacobi kernel");
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotBlockSvd, BlockSvdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Arg<ffi::AnyBuffer>()  // sizes
                                  .Ret<ffi::AnyBuffer>()  // U
                                  .Ret<ffi::AnyBuffer>()  // s
                                  .Ret<ffi::AnyBuffer>()  // Vt
                                  .Attr<double>("tol")
                                  .Attr<int64_t>("max_sweeps")
                                  .Attr<int64_t>("with_v"));
