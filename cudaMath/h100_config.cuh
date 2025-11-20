#ifndef _H100_CONFIG_CUH
#define _H100_CONFIG_CUH

/**
 * =============================================================================
 * H100 (Hopper Architecture SM90) Optimization Configuration
 * =============================================================================
 *
 * This header defines compile-time configuration for NVIDIA H100 GPUs
 *
 * H100 Architecture Specifications:
 * - 144 SMs (Streaming Multiprocessors)
 * - 128 FP32 CUDA cores per SM = 18,432 CUDA cores total
 * - 2,048 threads per SM max
 * - 65,536 registers per SM (32-bit registers)
 * - 228 KB shared memory per SM
 * - 50 MB L2 cache (shared across all SMs)
 * - Compute Capability 9.0
 *
 * Key Optimizations for H100:
 * 1. Higher occupancy: More threads per SM than Ampere/Ada
 * 2. Larger shared memory: 228 KB vs 100-164 KB on previous gens
 * 3. Async memory operations: cp.async.bulk for faster data movement
 * 4. Thread block clustering: cooperative groups for inter-SM communication
 * 5. TMA (Tensor Memory Accelerator): specialized memory copy engine
 */

// =============================================================================
// Thread Configuration for H100
// =============================================================================

/**
 * RECOMMENDED CONFIGURATION FOR H100:
 *
 * Goal: Saturate all 144 SMs with optimal occupancy
 *
 * Thread blocks: 256-512 threads per block (best for register pressure)
 * Total threads: 150,000 - 200,000 (provides 66-88% theoretical occupancy)
 *
 * Example configs:
 * - 512 threads/block × 384 blocks = 196,608 threads (~66% occupancy)
 * - 256 threads/block × 768 blocks = 196,608 threads (~66% occupancy)
 * - 512 threads/block × 288 blocks = 147,456 threads (~50% occupancy)
 */

// Default: 512 threads per block (optimal for warp scheduling)
#ifndef H100_THREADS_PER_BLOCK
#define H100_THREADS_PER_BLOCK 512
#endif

// Default: 384 blocks (targets ~196K threads)
#ifndef H100_BLOCKS
#define H100_BLOCKS 384
#endif

// Keys processed per thread per kernel launch
// Lower values = less register pressure, more frequent kernel launches
// Higher values = better throughput, higher register usage
// Recommended: 64-128 for H100 (vs 256-1024 on RTX 4090)
#ifndef H100_KEYS_PER_THREAD
#define H100_KEYS_PER_THREAD 64
#endif

// =============================================================================
// Launch Bounds and Occupancy Control
// =============================================================================

/**
 * __launch_bounds__ controls occupancy tuning
 * Format: __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)
 *
 * For H100:
 * - maxThreadsPerBlock: 512 (allows flexible scheduling)
 * - minBlocksPerMultiprocessor: 2 (ensures at least 2 blocks per SM)
 *
 * This ensures:
 * - 2 blocks × 512 threads = 1,024 threads per SM minimum
 * - 144 SMs × 1,024 = 147,456 total threads minimum
 * - Leaves headroom for register allocation
 */
#define H100_LAUNCH_BOUNDS __launch_bounds__(H100_THREADS_PER_BLOCK, 2)

// =============================================================================
// Shared Memory Configuration
// =============================================================================

/**
 * H100 has 228 KB shared memory per SM
 * We can afford to use shared memory for staging x/y coordinates
 *
 * USE_SHARED_STAGE: Enable shared memory staging for coordinates
 * - Reduces global memory traffic
 * - Better for high memory pressure workloads
 * - Costs: shared memory capacity (limits occupancy slightly)
 *
 * Memory usage per block:
 * - X coordinates: 512 threads × 8 words × 4 bytes = 16 KB
 * - Y coordinates: 512 threads × 8 words × 4 bytes = 16 KB
 * - Chain buffer: 512 threads × 8 words × 4 bytes = 16 KB
 * Total: ~48 KB per block (well within 228 KB limit)
 */
#ifndef USE_SHARED_STAGE
#define USE_SHARED_STAGE 0  // Disabled by default, enable if memory-bound
#endif

// Shared memory padding to avoid bank conflicts (32 banks on H100)
#define SHARED_MEMORY_PADDING 1  // Add 1 word padding per row

// =============================================================================
// Async Memory Operations (H100 Hopper Feature)
// =============================================================================

/**
 * H100 introduces cp.async.bulk for efficient memory copies
 * Benefits:
 * - Offloads memory copy to dedicated hardware
 * - Frees up threads for computation during data transfer
 * - Better pipelining of memory and compute
 *
 * USE_CP_ASYNC: Enable asynchronous memory operations
 * - Only useful if kernel is memory-bound (check with profiler)
 * - Requires SM90 (Compute Capability 9.0)
 */
#ifndef USE_CP_ASYNC
#define USE_CP_ASYNC 0  // Disabled by default, enable after profiling
#endif

// =============================================================================
// Register Pressure Management
// =============================================================================

/**
 * H100 has 65,536 32-bit registers per SM
 * With 2 blocks per SM × 512 threads = 1,024 threads per SM
 * Available: 65,536 / 1,024 = 64 registers per thread
 *
 * Current register usage estimate:
 * - x[8], y[8]: 16 registers
 * - digest[5]: 5 registers
 * - inverse[8]: 8 registers
 * - SHA256 w[16] + state: ~24 registers
 * - RIPEMD160 state: ~10 registers
 * - Loop counters, temps: ~10 registers
 * Total: ~73 registers (OVER BUDGET!)
 *
 * Solutions:
 * 1. Break main loop into smaller chunks (reduce live ranges)
 * 2. Move digest[5] to shared memory
 * 3. Reuse temporary arrays more aggressively
 * 4. Use smaller KEYS_PER_THREAD value
 */

// Maximum registers per thread hint for compiler
// Set to 64 to match our occupancy target
#define H100_MAX_REGISTERS_PER_THREAD 64

// =============================================================================
// Memory Access Optimizations
// =============================================================================

/**
 * H100 Memory Hierarchy:
 * - L1 cache: 256 KB per SM (larger than Ampere's 192 KB)
 * - L2 cache: 50 MB (shared across all SMs)
 * - Global memory bandwidth: 3.35 TB/s (HBM3)
 *
 * Optimizations:
 * 1. Use __restrict__ on all global pointers (enables better scheduling)
 * 2. Use __ldg() for read-only data (uses texture cache path)
 * 3. Align all buffers to 128-byte boundaries (optimal for coalescing)
 * 4. Use L2 cache persistence for frequently-accessed data
 */

// Force 128-byte alignment for all device buffers
#define H100_MEMORY_ALIGNMENT 128

// Enable read-only data cache (__ldg) for constant coefficient arrays
#ifndef USE_LDG_LOADS
#define USE_LDG_LOADS 1  // Enabled by default
#endif

// =============================================================================
// Hopper-Specific PTX Instructions
// =============================================================================

/**
 * H100 supports all Ampere/Ada PTX instructions plus new features:
 * - Tensor Memory Accelerator (TMA) for bulk transfers
 * - Distributed shared memory
 * - Thread block clusters
 * - Enhanced async operations
 *
 * For BitCrack, most relevant are:
 * - cp.async.bulk.tensor (for large data staging)
 * - Existing LOP3, funnel shifts, etc. (already implemented)
 */

#define USE_FAST_MATH_PTX 1  // Enable all PTX optimizations (Phases 3-4)

// =============================================================================
// Loop Unrolling Pragmas
// =============================================================================

/**
 * Unroll key loops to reduce overhead and improve instruction-level parallelism
 * Be conservative: over-unrolling increases register pressure
 */
#define UNROLL_HASH_LOOPS 1      // Unroll SHA256/RIPEMD160 rounds
#define UNROLL_ECC_LOOPS 0       // Don't unroll ECC loops (too large)
#define UNROLL_BATCH_LOOPS 1     // Unroll batch inversion setup loop

// =============================================================================
// Warp Specialization for Batch Inversion
// =============================================================================

/**
 * H100 has excellent warp scheduling
 * We can specialize warps for different tasks:
 * - Compute warps: Hash generation, ECC operations
 * - Memory warps: Prefetch x/y coordinates, write results
 *
 * Benefits:
 * - Better instruction throughput (less divergence)
 * - Improved memory latency hiding
 *
 * Note: Requires careful synchronization to avoid race conditions
 */
#ifndef USE_WARP_SPECIALIZATION
#define USE_WARP_SPECIALIZATION 0  // Experimental, disabled by default
#endif

// =============================================================================
// Auto-Tuning Helper Macros
// =============================================================================

/**
 * Compile-time assertions to catch configuration errors
 */
#if (H100_THREADS_PER_BLOCK < 128) || (H100_THREADS_PER_BLOCK > 1024)
#error "H100_THREADS_PER_BLOCK must be between 128 and 1024"
#endif

#if (H100_THREADS_PER_BLOCK % 32) != 0
#error "H100_THREADS_PER_BLOCK must be a multiple of 32 (warp size)"
#endif

#if (H100_KEYS_PER_THREAD < 16) || (H100_KEYS_PER_THREAD > 256)
#warning "H100_KEYS_PER_THREAD outside recommended range (16-256)"
#endif

// Total threads: should target 150K-200K for H100
#define H100_TOTAL_THREADS (H100_BLOCKS * H100_THREADS_PER_BLOCK)

#if (H100_TOTAL_THREADS < 100000) || (H100_TOTAL_THREADS > 250000)
#warning "Total threads outside recommended range for H100 (100K-250K)"
#endif

// =============================================================================
// Performance Estimation
// =============================================================================

/**
 * With default configuration:
 * - 384 blocks × 512 threads = 196,608 threads
 * - 64 keys per thread per iteration
 * - Total keys per iteration: 196,608 × 64 = 12,582,912 keys
 *
 * Theoretical occupancy:
 * - H100 max: 144 SMs × 2,048 threads/SM = 294,912 threads
 * - Our config: 196,608 threads
 * - Occupancy: 196,608 / 294,912 = 66.7%
 *
 * Register-limited occupancy:
 * - 65,536 registers per SM
 * - 64 registers per thread
 * - Max threads: 65,536 / 64 = 1,024 threads per SM
 * - Our config: 512 threads per block × 2 blocks = 1,024 threads per SM ✓
 *
 * Shared memory occupancy (if USE_SHARED_STAGE enabled):
 * - 228 KB per SM
 * - ~48 KB per block
 * - Max blocks: 228 / 48 = 4.75, limited to 4 blocks per SM
 * - Our config: 2 blocks per SM ✓ (well within limit)
 */

// =============================================================================
// Build Info and Version
// =============================================================================

#define H100_OPTIMIZATION_VERSION "1.0.0"
#define H100_REQUIRED_COMPUTE_CAP 90  // Compute Capability 9.0 (H100)

// Compile-time check for compute capability
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#warning "H100 optimizations require SM90 (Compute Capability 9.0). Some features will be disabled."
#endif

#endif // _H100_CONFIG_CUH
