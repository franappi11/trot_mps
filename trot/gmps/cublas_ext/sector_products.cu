// The trial GEMM of the dense engine's fused site steps in cuBLAS, one DGEMM per particle-number sector on the rows of
// that sector: an XLA FFI custom call (trot.gmps.grouped_gemm.sector_products, TROT_TRIAL_GEMM=cublas).
//
// Inputs (row-major), each with any leading batch dimensions (vmap_method="expand_dims": the walkers of a vmap; an
// input not batched has leading dimensions of size 1 and is shared by all walkers):
//   x       (..., rows, in_cols) float64   the environment rows (first, second, member) and the trial bond's states
//   perm    (..., rows) int64              the rows sorted by sector, stably, the rows in no sector last
//   counts  (..., G) int64                 the rows of each sector (on the device; copied to the host here)
//   blocks  (..., P) float64               the site's sector blocks, pack_blocks: block s (width[s], ncols[s]) at w_off[s]
// Attributes: start, width, ncols, w_off (G,) int64 per sector (its columns [start, start + width) of x, its block),
//   in_cols, ldz.
// Output: z (..., rows, ldz) float64, B walkers (the largest batch of the inputs). For walker b and position i of sector
//   s's rows (first_s <= i < first_s + counts[b, s], first_s the counts before s), z[b, i, :ncols[s]] =
//   x[b, perm[b, i], start[s] : start[s] + width[s]] @ blocks[b] block s. Nothing else is written.
//
// XLA compiles static shapes, and cuBLAS takes the matrix sizes on the host, so the counts (walker data) of all walkers
// are copied to the host and the stream is synchronised once per call. Each sector's rows are gathered into one packed
// operand (scratch memory from XLA's allocator, the exact size) and multiplied by its block with one cublasDgemm. Not
// command-buffer compatible (the synchronisation), so XLA runs it outside its CUDA graphs.
//
// The walkers come in one call (expand_dims) rather than one call each (sequential, a while loop around the call):
// job 7390782 ran the 8x8 measurement with "sequential" and XLA asked for a 90.75 GiB temp buffer (the Triton path,
// job 7390781: 62.8 GB peak). The loop and its copies are the suspected cause, not a confirmed one; this also makes
// one host synchronisation per call instead of one per walker.
//
// Build: build.sh (nvcc, cuBLAS, the FFI headers of the installed jaxlib).

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

// out[r, k] = x[perm[first + r], start + k] for r < count, k < width: the sector's rows, packed (row stride width).
__global__ void GatherRows(const double* __restrict__ x, const int64_t* __restrict__ perm, int64_t first,
                           int64_t count, int64_t in_cols, int64_t start, int64_t width, double* __restrict__ out) {
  const int64_t total = count * width;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t r = i / width;
    const int64_t k = i - r * width;
    out[i] = x[perm[first + r] * in_cols + start + k];
  }
}

ffi::Error CudaError(cudaError_t error, const std::string& what) {
  return ffi::Error::Internal("sector_products: " + what + ": " + cudaGetErrorString(error));
}

// One cuBLAS handle per host thread (XLA may run executables from several threads), made on first use.
cublasHandle_t Handle() {
  thread_local cublasHandle_t handle = nullptr;
  if (handle == nullptr && cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    handle = nullptr;
  }
  return handle;
}

// The product of a buffer's dimensions before its last `trailing` ones: its walkers.
int64_t Batch(ffi::Span<const int64_t> dims, size_t trailing) {
  int64_t batch = 1;
  for (size_t d = 0; d + trailing < dims.size(); ++d) batch *= dims[d];
  return batch;
}

// ----------------------------------------------------------------------------------------------------------------------
// The grouped variants (TrotSectorProductsGrouped, TrotMappedProductsGrouped; 2026-11-19, TROT_CUBLAS_GROUPED=1): the
// same arguments, products and output as the per-sector handlers, in two launches per call whatever the number of
// (walker, sector) products: one gather kernel for the rows of every product (a table of segments copied to the
// device) and one cublasDgemmGroupedBatched over all of them (one group per product: their sizes differ). With pair
// keys the 8x8 measurement's energy environments have ~46 sectors per site of a few to a few hundred rows; their
// per-sector launches (a gather and a DGEMM each, ~5 us kernels) left the GPU idle 40% of that time (profile 7506482).
// The counts still come to the host once per call (cuBLAS takes the sizes on the host).
// ----------------------------------------------------------------------------------------------------------------------

// One product's rows: count rows of `width` entries gathered to out[packed .. packed + count * width) (row stride
// width). Sector products: row r is x[x_off + perm[perm_off + r] * in_cols + start + k]; mapped products:
// x[row_base[perm[perm_off + r]] + colmap[start + k]] (start: the sector's offset in colmap).
struct Segment {
  int64_t x_off;
  int64_t perm_off;
  int64_t count;
  int64_t start;
  int64_t width;
  int64_t packed;
};

// One DGEMM of a call: row-major C (n, m) = rows (n, k) @ block (k, m), i.e. column-major C^T = block^T rows^T.
struct Product {
  const double* block;
  const double* rows;
  double* out;
  int64_t m;    // ncols
  int64_t n;    // count
  int64_t k;    // width
  int64_t ldc;  // ldz
};

__global__ void GatherSegments(const double* __restrict__ x, const int64_t* __restrict__ perm,
                               const Segment* __restrict__ segments, int64_t n_segments, int64_t in_cols,
                               double* __restrict__ out) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t q = blockIdx.y; q < n_segments; q += gridDim.y) {
    const Segment s = segments[q];
    const int64_t total = s.count * s.width;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
      const int64_t r = i / s.width;
      const int64_t k = i - r * s.width;
      out[s.packed + i] = x[s.x_off + perm[s.perm_off + r] * in_cols + s.start + k];
    }
  }
}

__global__ void GatherMappedSegments(const double* __restrict__ x, const int64_t* __restrict__ row_base,
                                     const int64_t* __restrict__ perm, const int64_t* __restrict__ colmap,
                                     const Segment* __restrict__ segments, int64_t n_segments,
                                     double* __restrict__ out) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t q = blockIdx.y; q < n_segments; q += gridDim.y) {
    const Segment s = segments[q];
    const int64_t total = s.count * s.width;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
      const int64_t r = i / s.width;
      const int64_t k = i - r * s.width;
      out[s.packed + i] = x[row_base[perm[s.perm_off + r]] + colmap[s.start + k]];
    }
  }
}

// The launch grid of a gather over segments: y one segment (looping past 65535), x enough blocks of 256 threads for
// the largest segment (at most 1024; the threads loop past it).
dim3 SegmentGrid(int64_t n_segments, int64_t largest) {
  const int64_t x = std::min<int64_t>(std::max<int64_t>((largest + 255) / 256, 1), 1024);
  const int64_t y = std::min<int64_t>(std::max<int64_t>(n_segments, 1), 65535);
  return dim3(static_cast<unsigned>(x), static_cast<unsigned>(y));
}

// The segment table in scratch memory, copied there on the stream (from pageable memory: the copy is staged before
// cudaMemcpyAsync returns, so the vector may go).
ffi::Error UploadSegments(cudaStream_t stream, ffi::ScratchAllocator& scratch, const std::vector<Segment>& segments,
                          Segment** device, const std::string& what) {
  auto memory = scratch.Allocate(segments.size() * sizeof(Segment), 16);
  if (!memory.has_value()) return ffi::Error::Internal(what + ": no scratch memory for the segment table");
  *device = static_cast<Segment*>(*memory);
  const cudaError_t error = cudaMemcpyAsync(*device, segments.data(), segments.size() * sizeof(Segment),
                                            cudaMemcpyHostToDevice, stream);
  if (error != cudaSuccess) {
    return ffi::Error::Internal(what + ": copying the segment table: " + cudaGetErrorString(error));
  }
  return ffi::Error::Success();
}

// All products in one cublasDgemmGroupedBatched (the pointer arrays in scratch memory; the sizes, leading dimensions
// and scalars on the host, one group per product); where cuBLAS does not support it (CUBLAS_STATUS_NOT_SUPPORTED), one
// cublasDgemm per product as the per-sector handlers do.
ffi::Error GroupedGemms(cudaStream_t stream, ffi::ScratchAllocator& scratch, cublasHandle_t handle,
                        const std::vector<Product>& products, const std::string& what) {
  const size_t P = products.size();
  if (P == 0) return ffi::Error::Success();
  if (P > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return ffi::Error::InvalidArgument(what + ": too many products for one grouped call");
  }
  std::vector<cublasOperation_t> op(P, CUBLAS_OP_N);
  std::vector<int> m(P), n(P), k(P), lda(P), ldb(P), ldc(P), group_size(P, 1);
  std::vector<double> one(P, 1.0), zero(P, 0.0);
  std::vector<const void*> pointers(3 * P);  // the blocks, the gathered rows, the outputs
  for (size_t p = 0; p < P; ++p) {
    const Product& q = products[p];
    if (q.m > std::numeric_limits<int>::max() || q.n > std::numeric_limits<int>::max() ||
        q.k > std::numeric_limits<int>::max() || q.ldc > std::numeric_limits<int>::max()) {
      return ffi::Error::InvalidArgument(what + ": a product exceeds cuBLAS's int sizes");
    }
    m[p] = static_cast<int>(q.m);
    n[p] = static_cast<int>(q.n);
    k[p] = static_cast<int>(q.k);
    lda[p] = static_cast<int>(q.m);
    ldb[p] = static_cast<int>(q.k);
    ldc[p] = static_cast<int>(q.ldc);
    pointers[p] = q.block;
    pointers[P + p] = q.rows;
    pointers[2 * P + p] = q.out;
  }
  auto memory = scratch.Allocate(pointers.size() * sizeof(void*), 16);
  if (!memory.has_value()) return ffi::Error::Internal(what + ": no scratch memory for the pointer arrays");
  void** device = static_cast<void**>(*memory);
  cudaError_t error = cudaMemcpyAsync(device, pointers.data(), pointers.size() * sizeof(void*),
                                      cudaMemcpyHostToDevice, stream);
  if (error != cudaSuccess) {
    return ffi::Error::Internal(what + ": copying the pointer arrays: " + cudaGetErrorString(error));
  }
  const cublasStatus_t status = cublasDgemmGroupedBatched(
      handle, op.data(), op.data(), m.data(), n.data(), k.data(), one.data(),
      reinterpret_cast<const double* const*>(device), lda.data(), reinterpret_cast<const double* const*>(device + P),
      ldb.data(), zero.data(), reinterpret_cast<double* const*>(device + 2 * P), ldc.data(), static_cast<int>(P),
      group_size.data());
  if (status == CUBLAS_STATUS_SUCCESS) return ffi::Error::Success();
  if (status != CUBLAS_STATUS_NOT_SUPPORTED) {
    return ffi::Error::Internal(what + ": cublasDgemmGroupedBatched failed with status " +
                                std::to_string(static_cast<int>(status)));
  }
  const double alpha = 1.0, beta = 0.0;
  for (const Product& q : products) {
    const cublasStatus_t single = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(q.m),
                                              static_cast<int>(q.n), static_cast<int>(q.k), &alpha, q.block,
                                              static_cast<int>(q.m), q.rows, static_cast<int>(q.k), &beta, q.out,
                                              static_cast<int>(q.ldc));
    if (single != CUBLAS_STATUS_SUCCESS) {
      return ffi::Error::Internal(what + ": cublasDgemm failed with status " +
                                  std::to_string(static_cast<int>(single)));
    }
  }
  return ffi::Error::Success();
}

ffi::Error SectorProductsRun(bool grouped, cudaStream_t stream, ffi::ScratchAllocator& scratch, ffi::AnyBuffer x_any,
                             ffi::AnyBuffer perm_any, ffi::AnyBuffer counts_any, ffi::AnyBuffer blocks_any,
                             ffi::Result<ffi::AnyBuffer> z_any, ffi::Span<const int64_t> start,
                             ffi::Span<const int64_t> width, ffi::Span<const int64_t> ncols,
                             ffi::Span<const int64_t> w_off, int64_t in_cols, int64_t ldz) {
  if (x_any.element_type() != ffi::DataType::F64 || blocks_any.element_type() != ffi::DataType::F64 ||
      z_any->element_type() != ffi::DataType::F64 || perm_any.element_type() != ffi::DataType::S64 ||
      counts_any.element_type() != ffi::DataType::S64) {
    return ffi::Error::InvalidArgument("sector_products: x, blocks, z must be float64 and perm, counts int64");
  }
  const size_t G = start.size();
  if (width.size() != G || ncols.size() != G || w_off.size() != G) {
    return ffi::Error::InvalidArgument("sector_products: the sector tables differ in length");
  }
  const auto x_dims = x_any.dimensions(), perm_dims = perm_any.dimensions();
  const auto counts_dims = counts_any.dimensions(), blocks_dims = blocks_any.dimensions();
  const auto z_dims = z_any->dimensions();
  if (x_dims.size() < 2 || perm_dims.size() < 1 || counts_dims.size() < 1 || blocks_dims.size() < 1 ||
      z_dims.size() < 2) {
    return ffi::Error::InvalidArgument("sector_products: an input has too few dimensions");
  }
  const int64_t rows = perm_dims[perm_dims.size() - 1];
  const int64_t n_blocks = blocks_dims[blocks_dims.size() - 1];
  if (x_dims[x_dims.size() - 1] != in_cols || x_dims[x_dims.size() - 2] != rows ||
      counts_dims[counts_dims.size() - 1] != static_cast<int64_t>(G) || z_dims[z_dims.size() - 1] != ldz ||
      z_dims[z_dims.size() - 2] != rows) {
    return ffi::Error::InvalidArgument("sector_products: x, perm, counts and z do not match the attributes");
  }
  const int64_t bx = Batch(x_dims, 2), bp = Batch(perm_dims, 1), bc = Batch(counts_dims, 1);
  const int64_t bb = Batch(blocks_dims, 1), B = Batch(z_dims, 2);
  for (int64_t b : {bx, bp, bc, bb}) {
    if (b != 1 && b != B) return ffi::Error::InvalidArgument("sector_products: the inputs' walkers differ");
  }
  for (size_t s = 0; s < G; ++s) {
    if (ncols[s] > ldz || start[s] < 0 || start[s] + width[s] > in_cols || w_off[s] + width[s] * ncols[s] > n_blocks) {
      return ffi::Error::InvalidArgument("sector_products: sector " + std::to_string(s) + " is out of range");
    }
  }
  if (G == 0 || rows == 0 || B == 0) {
    return ffi::Error::Success();
  }
  // Per-walker strides; 0 for an input every walker shares.
  const int64_t sx = bx == 1 ? 0 : rows * in_cols, sp = bp == 1 ? 0 : rows, sc = bc == 1 ? 0 : static_cast<int64_t>(G);
  const int64_t sb = bb == 1 ? 0 : n_blocks;
  const double* x = static_cast<const double*>(x_any.untyped_data());
  const int64_t* perm = static_cast<const int64_t*>(perm_any.untyped_data());
  const double* blocks = static_cast<const double*>(blocks_any.untyped_data());
  double* out = static_cast<double*>(z_any->untyped_data());

  std::vector<int64_t> count(static_cast<size_t>(bc) * G);
  cudaError_t error = cudaMemcpyAsync(count.data(), counts_any.untyped_data(), count.size() * sizeof(int64_t),
                                      cudaMemcpyDeviceToHost, stream);
  if (error != cudaSuccess) return CudaError(error, "copying the sector counts");
  error = cudaStreamSynchronize(stream);
  if (error != cudaSuccess) return CudaError(error, "waiting for the sector counts");

  int64_t packed = 0;
  for (int64_t b = 0; b < B; ++b) {
    int64_t total_rows = 0;
    for (size_t s = 0; s < G; ++s) {
      const int64_t c = count[b * sc + s];
      if (c < 0) return ffi::Error::InvalidArgument("sector_products: a negative count");
      packed += c * width[s];
      total_rows += c;
    }
    if (total_rows > rows) return ffi::Error::InvalidArgument("sector_products: the counts exceed the rows");
  }
  double* gathered = nullptr;
  if (packed > 0) {
    // XLA's FFI allocator refuses alignments above 16 bytes (job 7389191: every call failed with 256); its blocks
    // come 256-byte aligned anyway.
    auto memory = scratch.Allocate(static_cast<size_t>(packed) * sizeof(double), 16);
    if (!memory.has_value()) {
      return ffi::Error::Internal("sector_products: no scratch memory for the packed rows (" +
                                  std::to_string(packed * sizeof(double)) + " bytes)");
    }
    gathered = static_cast<double*>(*memory);
  }

  cublasHandle_t handle = Handle();
  if (handle == nullptr) return ffi::Error::Internal("sector_products: cublasCreate failed");
  if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
    return ffi::Error::Internal("sector_products: cublasSetStream failed");
  }
  const double one = 1.0, zero = 0.0;
  int64_t offset = 0;
  if (grouped) {  // every product's rows in one gather, every DGEMM in one grouped call
    std::vector<Segment> segments;
    std::vector<Product> products;
    int64_t largest = 0;
    for (int64_t b = 0; b < B; ++b) {
      int64_t first = 0;
      for (size_t s = 0; s < G; ++s) {
        const int64_t c = count[b * sc + s];
        if (c > 0 && ncols[s] > 0) {
          double* rows_out = out + (b * rows + first) * ldz;
          if (width[s] == 0) {  // an empty inner dimension: the products are zero
            error = cudaMemset2DAsync(rows_out, ldz * sizeof(double), 0, ncols[s] * sizeof(double), c, stream);
            if (error != cudaSuccess) return CudaError(error, "zeroing the products of an empty sector");
          } else {
            segments.push_back(Segment{b * sx, b * sp + first, c, start[s], width[s], offset});
            products.push_back(Product{blocks + b * sb + w_off[s], gathered + offset, rows_out, ncols[s], c,
                                       width[s], ldz});
            largest = std::max(largest, c * width[s]);
            offset += c * width[s];
          }
        }
        first += c;
      }
    }
    if (segments.empty()) return ffi::Error::Success();
    Segment* table = nullptr;
    ffi::Error uploaded = UploadSegments(stream, scratch, segments, &table, "sector_products");
    if (uploaded.failure()) return uploaded;
    GatherSegments<<<SegmentGrid(static_cast<int64_t>(segments.size()), largest), 256, 0, stream>>>(
        x, perm, table, static_cast<int64_t>(segments.size()), in_cols, gathered);
    error = cudaGetLastError();
    if (error != cudaSuccess) return CudaError(error, "launching the segment gather");
    return GroupedGemms(stream, scratch, handle, products, "sector_products");
  }
  for (int64_t b = 0; b < B; ++b) {
    int64_t first = 0;
    for (size_t s = 0; s < G; ++s) {
      const int64_t c = count[b * sc + s];
      if (c > 0 && ncols[s] > 0) {
        double* rows_out = out + (b * rows + first) * ldz;
        if (width[s] == 0) {  // an empty inner dimension: the products are zero
          error = cudaMemset2DAsync(rows_out, ldz * sizeof(double), 0, ncols[s] * sizeof(double), c, stream);
          if (error != cudaSuccess) return CudaError(error, "zeroing the products of an empty sector");
        } else {
          const int64_t total = c * width[s];
          const int threads = 256;
          const int64_t needed = (total + threads - 1) / threads;
          const int grid = static_cast<int>(needed < 65535 ? needed : 65535);
          GatherRows<<<grid, threads, 0, stream>>>(x + b * sx, perm + b * sp, first, c, in_cols, start[s], width[s],
                                                   gathered + offset);
          error = cudaGetLastError();
          if (error != cudaSuccess) return CudaError(error, "launching the row gather");
          // Row-major C (c, ncols) = A (c, width) B (width, ncols) is column-major C^T = B^T A^T.
          const cublasStatus_t status = cublasDgemm(
              handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(ncols[s]), static_cast<int>(c),
              static_cast<int>(width[s]), &one, blocks + b * sb + w_off[s], static_cast<int>(ncols[s]),
              gathered + offset, static_cast<int>(width[s]), &zero, rows_out, static_cast<int>(ldz));
          if (status != CUBLAS_STATUS_SUCCESS) {
            return ffi::Error::Internal("sector_products: cublasDgemm failed with status " +
                                        std::to_string(static_cast<int>(status)));
          }
          offset += total;
        }
      }
      first += c;
    }
  }
  return ffi::Error::Success();
}

ffi::Error SectorProductsImpl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x_any,
                              ffi::AnyBuffer perm_any, ffi::AnyBuffer counts_any, ffi::AnyBuffer blocks_any,
                              ffi::Result<ffi::AnyBuffer> z_any, ffi::Span<const int64_t> start,
                              ffi::Span<const int64_t> width, ffi::Span<const int64_t> ncols,
                              ffi::Span<const int64_t> w_off, int64_t in_cols, int64_t ldz) {
  return SectorProductsRun(false, stream, scratch, x_any, perm_any, counts_any, blocks_any, z_any, start, width, ncols,
                           w_off, in_cols, ldz);
}

ffi::Error SectorProductsGroupedImpl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x_any,
                                     ffi::AnyBuffer perm_any, ffi::AnyBuffer counts_any, ffi::AnyBuffer blocks_any,
                                     ffi::Result<ffi::AnyBuffer> z_any, ffi::Span<const int64_t> start,
                                     ffi::Span<const int64_t> width, ffi::Span<const int64_t> ncols,
                                     ffi::Span<const int64_t> w_off, int64_t in_cols, int64_t ldz) {
  return SectorProductsRun(true, stream, scratch, x_any, perm_any, counts_any, blocks_any, z_any, start, width, ncols,
                           w_off, in_cols, ldz);
}


// ----------------------------------------------------------------------------------------------------------------------
// The mapped variant (trot.gmps.grouped_gemm.mapped_products; the propagation's walker-first right environments,
// TROT_PROP_GEMM=cublas): a row's inner entries are not a contiguous column range of a (rows, in_cols) matrix but
// x[row_base[row] + colmap[k_off[s] + k]] for k < K[s], any layout. Inputs: x (any shape) float64, row_base (rows,) int64
// (each row's offset in x), perm (rows,) int64 (the rows sorted by sector, the rows in no sector last), counts (G,) int64
// (on the device; copied to the host), colmap (sum K,) int64, blocks (P,) float64 (block s (K[s], ncols[s]) row-major
// at w_off[s]). Attributes K, k_off, ncols, w_off (G,), ldz. Output z (rows, ldz): position i of sector s's rows holds
// z[i, :ncols[s]] = gathered row times block s; nothing else is written. No batch dimensions: the walkers are pooled
// into the rows before the call (vmap_method sequential otherwise).
// ----------------------------------------------------------------------------------------------------------------------

// out[r, k] = x[row_base[perm[first + r]] + colmap[k]] for r < count, k < K (row stride K).
__global__ void GatherMapped(const double* __restrict__ x, const int64_t* __restrict__ row_base,
                             const int64_t* __restrict__ perm, int64_t first, int64_t count,
                             const int64_t* __restrict__ colmap, int64_t K, double* __restrict__ out) {
  const int64_t total = count * K;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t r = i / K;
    const int64_t k = i - r * K;
    out[i] = x[row_base[perm[first + r]] + colmap[k]];
  }
}

ffi::Error MappedProductsRun(bool grouped, cudaStream_t stream, ffi::ScratchAllocator& scratch, ffi::AnyBuffer x_any,
                             ffi::AnyBuffer base_any, ffi::AnyBuffer perm_any, ffi::AnyBuffer counts_any,
                             ffi::AnyBuffer colmap_any, ffi::AnyBuffer blocks_any, ffi::Result<ffi::AnyBuffer> z_any,
                             ffi::Span<const int64_t> kdim, ffi::Span<const int64_t> k_off,
                             ffi::Span<const int64_t> ncols, ffi::Span<const int64_t> w_off, int64_t ldz) {
  if (x_any.element_type() != ffi::DataType::F64 || blocks_any.element_type() != ffi::DataType::F64 ||
      z_any->element_type() != ffi::DataType::F64 || base_any.element_type() != ffi::DataType::S64 ||
      perm_any.element_type() != ffi::DataType::S64 || counts_any.element_type() != ffi::DataType::S64 ||
      colmap_any.element_type() != ffi::DataType::S64) {
    return ffi::Error::InvalidArgument("mapped_products: x, blocks, z must be float64 and the index arrays int64");
  }
  const size_t G = kdim.size();
  if (k_off.size() != G || ncols.size() != G || w_off.size() != G) {
    return ffi::Error::InvalidArgument("mapped_products: the sector tables differ in length");
  }
  const int64_t rows = static_cast<int64_t>(perm_any.element_count());
  const int64_t n_x = static_cast<int64_t>(x_any.element_count());
  const int64_t n_map = static_cast<int64_t>(colmap_any.element_count());
  const int64_t n_blocks = static_cast<int64_t>(blocks_any.element_count());
  if (static_cast<int64_t>(base_any.element_count()) != rows ||
      static_cast<int64_t>(counts_any.element_count()) != static_cast<int64_t>(G) ||
      static_cast<int64_t>(z_any->element_count()) != rows * ldz) {
    return ffi::Error::InvalidArgument("mapped_products: row_base, counts or z do not match perm and the attributes");
  }
  for (size_t s = 0; s < G; ++s) {
    if (ncols[s] > ldz || kdim[s] < 0 || k_off[s] < 0 || k_off[s] + kdim[s] > n_map ||
        w_off[s] + kdim[s] * ncols[s] > n_blocks) {
      return ffi::Error::InvalidArgument("mapped_products: sector " + std::to_string(s) + " is out of range");
    }
  }
  if (G == 0 || rows == 0 || n_x == 0) return ffi::Error::Success();
  const double* x = static_cast<const double*>(x_any.untyped_data());
  const int64_t* base = static_cast<const int64_t*>(base_any.untyped_data());
  const int64_t* perm = static_cast<const int64_t*>(perm_any.untyped_data());
  const int64_t* colmap = static_cast<const int64_t*>(colmap_any.untyped_data());
  const double* blocks = static_cast<const double*>(blocks_any.untyped_data());
  double* out = static_cast<double*>(z_any->untyped_data());

  std::vector<int64_t> count(G);
  cudaError_t error = cudaMemcpyAsync(count.data(), counts_any.untyped_data(), G * sizeof(int64_t),
                                      cudaMemcpyDeviceToHost, stream);
  if (error != cudaSuccess) return CudaError(error, "copying the sector counts");
  error = cudaStreamSynchronize(stream);
  if (error != cudaSuccess) return CudaError(error, "waiting for the sector counts");
  int64_t packed = 0, total_rows = 0;
  for (size_t s = 0; s < G; ++s) {
    if (count[s] < 0) return ffi::Error::InvalidArgument("mapped_products: a negative count");
    packed += count[s] * kdim[s];
    total_rows += count[s];
  }
  if (total_rows > rows) return ffi::Error::InvalidArgument("mapped_products: the counts exceed the rows");
  double* gathered = nullptr;
  if (packed > 0) {
    auto memory = scratch.Allocate(static_cast<size_t>(packed) * sizeof(double), 16);  // XLA allows at most 16
    if (!memory.has_value()) {
      return ffi::Error::Internal("mapped_products: no scratch memory for the gathered rows (" +
                                  std::to_string(packed * sizeof(double)) + " bytes)");
    }
    gathered = static_cast<double*>(*memory);
  }
  cublasHandle_t handle = Handle();
  if (handle == nullptr) return ffi::Error::Internal("mapped_products: cublasCreate failed");
  if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
    return ffi::Error::Internal("mapped_products: cublasSetStream failed");
  }
  const double one = 1.0, zero = 0.0;
  int64_t first = 0, offset = 0;
  if (grouped) {  // every sector's rows in one gather, every DGEMM in one grouped call
    std::vector<Segment> segments;
    std::vector<Product> products;
    int64_t largest = 0;
    for (size_t s = 0; s < G; ++s) {
      const int64_t c = count[s];
      if (c > 0 && ncols[s] > 0) {
        double* rows_out = out + first * ldz;
        if (kdim[s] == 0) {
          error = cudaMemset2DAsync(rows_out, ldz * sizeof(double), 0, ncols[s] * sizeof(double), c, stream);
          if (error != cudaSuccess) return CudaError(error, "zeroing the products of an empty sector");
        } else {
          segments.push_back(Segment{0, first, c, k_off[s], kdim[s], offset});
          products.push_back(Product{blocks + w_off[s], gathered + offset, rows_out, ncols[s], c, kdim[s], ldz});
          largest = std::max(largest, c * kdim[s]);
          offset += c * kdim[s];
        }
      }
      first += c;
    }
    if (segments.empty()) return ffi::Error::Success();
    Segment* table = nullptr;
    ffi::Error uploaded = UploadSegments(stream, scratch, segments, &table, "mapped_products");
    if (uploaded.failure()) return uploaded;
    GatherMappedSegments<<<SegmentGrid(static_cast<int64_t>(segments.size()), largest), 256, 0, stream>>>(
        x, base, perm, colmap, table, static_cast<int64_t>(segments.size()), gathered);
    error = cudaGetLastError();
    if (error != cudaSuccess) return CudaError(error, "launching the mapped segment gather");
    return GroupedGemms(stream, scratch, handle, products, "mapped_products");
  }
  for (size_t s = 0; s < G; ++s) {
    const int64_t c = count[s];
    if (c > 0 && ncols[s] > 0) {
      double* rows_out = out + first * ldz;
      if (kdim[s] == 0) {
        error = cudaMemset2DAsync(rows_out, ldz * sizeof(double), 0, ncols[s] * sizeof(double), c, stream);
        if (error != cudaSuccess) return CudaError(error, "zeroing the products of an empty sector");
      } else {
        const int64_t total = c * kdim[s];
        const int threads = 256;
        const int64_t needed = (total + threads - 1) / threads;
        const int grid = static_cast<int>(needed < 65535 ? needed : 65535);
        GatherMapped<<<grid, threads, 0, stream>>>(x, base, perm, first, c, colmap + k_off[s], kdim[s],
                                                   gathered + offset);
        error = cudaGetLastError();
        if (error != cudaSuccess) return CudaError(error, "launching the mapped gather");
        // Row-major C (c, ncols) = A (c, K) B (K, ncols) is column-major C^T = B^T A^T.
        const cublasStatus_t status = cublasDgemm(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(ncols[s]), static_cast<int>(c),
            static_cast<int>(kdim[s]), &one, blocks + w_off[s], static_cast<int>(ncols[s]), gathered + offset,
            static_cast<int>(kdim[s]), &zero, rows_out, static_cast<int>(ldz));
        if (status != CUBLAS_STATUS_SUCCESS) {
          return ffi::Error::Internal("mapped_products: cublasDgemm failed with status " +
                                      std::to_string(static_cast<int>(status)));
        }
        offset += total;
      }
    }
    first += c;
  }
  return ffi::Error::Success();
}

ffi::Error MappedProductsImpl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x_any,
                              ffi::AnyBuffer base_any, ffi::AnyBuffer perm_any, ffi::AnyBuffer counts_any,
                              ffi::AnyBuffer colmap_any, ffi::AnyBuffer blocks_any, ffi::Result<ffi::AnyBuffer> z_any,
                              ffi::Span<const int64_t> kdim, ffi::Span<const int64_t> k_off,
                              ffi::Span<const int64_t> ncols, ffi::Span<const int64_t> w_off, int64_t ldz) {
  return MappedProductsRun(false, stream, scratch, x_any, base_any, perm_any, counts_any, colmap_any, blocks_any,
                           z_any, kdim, k_off, ncols, w_off, ldz);
}

ffi::Error MappedProductsGroupedImpl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x_any,
                                     ffi::AnyBuffer base_any, ffi::AnyBuffer perm_any, ffi::AnyBuffer counts_any,
                                     ffi::AnyBuffer colmap_any, ffi::AnyBuffer blocks_any,
                                     ffi::Result<ffi::AnyBuffer> z_any, ffi::Span<const int64_t> kdim,
                                     ffi::Span<const int64_t> k_off, ffi::Span<const int64_t> ncols,
                                     ffi::Span<const int64_t> w_off, int64_t ldz) {
  return MappedProductsRun(true, stream, scratch, x_any, base_any, perm_any, counts_any, colmap_any, blocks_any,
                           z_any, kdim, k_off, ncols, w_off, ldz);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorProducts, SectorProductsImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::AnyBuffer>()  // x
                                  .Arg<ffi::AnyBuffer>()  // perm
                                  .Arg<ffi::AnyBuffer>()  // counts
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Ret<ffi::AnyBuffer>()  // z
                                  .Attr<ffi::Span<const int64_t>>("start")
                                  .Attr<ffi::Span<const int64_t>>("width")
                                  .Attr<ffi::Span<const int64_t>>("ncols")
                                  .Attr<ffi::Span<const int64_t>>("w_off")
                                  .Attr<int64_t>("in_cols")
                                  .Attr<int64_t>("ldz"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotMappedProducts, MappedProductsImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::AnyBuffer>()  // x
                                  .Arg<ffi::AnyBuffer>()  // row_base
                                  .Arg<ffi::AnyBuffer>()  // perm
                                  .Arg<ffi::AnyBuffer>()  // counts
                                  .Arg<ffi::AnyBuffer>()  // colmap
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Ret<ffi::AnyBuffer>()  // z
                                  .Attr<ffi::Span<const int64_t>>("kdim")
                                  .Attr<ffi::Span<const int64_t>>("k_off")
                                  .Attr<ffi::Span<const int64_t>>("ncols")
                                  .Attr<ffi::Span<const int64_t>>("w_off")
                                  .Attr<int64_t>("ldz"));

// The grouped variants (one gather and one cublasDgemmGroupedBatched per call): the same bindings.
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotSectorProductsGrouped, SectorProductsGroupedImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::AnyBuffer>()  // x
                                  .Arg<ffi::AnyBuffer>()  // perm
                                  .Arg<ffi::AnyBuffer>()  // counts
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Ret<ffi::AnyBuffer>()  // z
                                  .Attr<ffi::Span<const int64_t>>("start")
                                  .Attr<ffi::Span<const int64_t>>("width")
                                  .Attr<ffi::Span<const int64_t>>("ncols")
                                  .Attr<ffi::Span<const int64_t>>("w_off")
                                  .Attr<int64_t>("in_cols")
                                  .Attr<int64_t>("ldz"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(TrotMappedProductsGrouped, MappedProductsGroupedImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::AnyBuffer>()  // x
                                  .Arg<ffi::AnyBuffer>()  // row_base
                                  .Arg<ffi::AnyBuffer>()  // perm
                                  .Arg<ffi::AnyBuffer>()  // counts
                                  .Arg<ffi::AnyBuffer>()  // colmap
                                  .Arg<ffi::AnyBuffer>()  // blocks
                                  .Ret<ffi::AnyBuffer>()  // z
                                  .Attr<ffi::Span<const int64_t>>("kdim")
                                  .Attr<ffi::Span<const int64_t>>("k_off")
                                  .Attr<ffi::Span<const int64_t>>("ncols")
                                  .Attr<ffi::Span<const int64_t>>("w_off")
                                  .Attr<int64_t>("ldz"));
