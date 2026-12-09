// RUN: env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt %s --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=PANELS --implicit-check-not=ttg.local_alloc
// RUN: sed 's/bf16/f16/g' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=PANELS --implicit-check-not=ttg.local_alloc
// RUN: sed '/%r7 = tt.dot/s/%b,/%other_b,/' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=DEFAULT
// RUN: sed 's/x128x/x64x/g' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=NARROW
// RUN: sed 's/sizePerThread = \[1, 8\]/sizePerThread = [1, 4]/' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=DEFAULT
// RUN: env TRITON_HCU_ENABLE_DS_READ_M=0 triton-opt %s --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=DEFAULT
// RUN: sed 's/hip:gfx938/hip:gfx946/' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx946 kPack=2" | FileCheck %s --check-prefix=PANELS --implicit-check-not=ttg.local_alloc
// RUN: sed -e 's/hip:gfx938/hip:gfx946/' -e 's/bf16/f16/g' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx946 kPack=2" | FileCheck %s --check-prefix=PANELS --implicit-check-not=ttg.local_alloc
// RUN: sed 's/hip:gfx938/hip:gfx946/' %s | env TRITON_HCU_ENABLE_DS_READ_M=0 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx946 kPack=2" | FileCheck %s --check-prefix=DEFAULT
// RUN: sed -e 's/32x64xbf16/64x64xbf16/g' -e 's/32x128xf32/64x128xf32/g' -e 's/warpsPerCTA = \[8, 1\]/warpsPerCTA = [4, 1]/' -e 's/warpsPerCTA = \[1, 8\]/warpsPerCTA = [1, 4]/' -e 's/"ttg.num-warps" = 8/"ttg.num-warps" = 4/' %s > %t.multi.mlir
// RUN: env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt %t.multi.mlir --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=MULTI --implicit-check-not=ttg.local_alloc
// RUN: sed 's/bf16/f16/g' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=MULTI --implicit-check-not=ttg.local_alloc
// RUN: sed 's/hip:gfx938/hip:gfx936/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx936 kPack=2" | FileCheck %s --check-prefix=MULTI --implicit-check-not=ttg.local_alloc
// RUN: sed 's/hip:gfx938/hip:gfx92a/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx92a kPack=2" | FileCheck %s --check-prefix=MULTI --implicit-check-not=ttg.local_alloc
// RUN: sed 's/hip:gfx938/hip:gfx946/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx946 kPack=2" | FileCheck %s --check-prefix=MULTI --implicit-check-not=ttg.local_alloc
// RUN: sed -e 's/hip:gfx938/hip:gfx946/' -e 's/bf16/f16/g' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx946 kPack=2" | FileCheck %s --check-prefix=MULTI --implicit-check-not=ttg.local_alloc
// RUN: sed -e 's/hip:gfx938/hip:gfx946/' -e 's/module attributes {/module attributes {hcu.wasp_partition_warps = array<i32: 4, 4>,/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx946 kPack=2" | FileCheck %s --check-prefix=ESCAPE --implicit-check-not=tilesPerWarp
// RUN: sed -e 's/-> tensor<64x128xf32, #out> {/-> (tensor<64x128xf32, #out>, tensor<64x128xf32, #out>) {/' -e 's/tt.return %result : tensor<64x128xf32, #out>/tt.return %result, %r0 : tensor<64x128xf32, #out>, tensor<64x128xf32, #out>/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=ESCAPE --implicit-check-not=tilesPerWarp
// RUN: sed '/%r7 = tt.dot/s/%b,/%other_b,/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=ESCAPE --implicit-check-not=tilesPerWarp
// RUN: sed '/%r7 = tt.dot/s/%lhs7,/%lhs0,/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=ESCAPE --implicit-check-not=tilesPerWarp
// RUN: sed -e 's/32x64xbf16/256x64xbf16/g' -e 's/x128x/x256x/g' -e 's/32x256xf32/256x256xf32/g' %s | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=LARGE --implicit-check-not=tilesPerWarp
// RUN: sed 's/module attributes {/module attributes {hcu.wasp_partition_warps = array<i32: 4, 4>,/' %t.multi.mlir | env TRITON_HCU_ENABLE_DS_READ_M=1 triton-opt --tritonhcu-accelerate-matmul="arch-generation-name=gfx938 kPack=2" | FileCheck %s --check-prefix=ESCAPE --implicit-check-not=tilesPerWarp

// A K-contiguous B load is shared across eight independent dots. Explicit
// matrix-read staging is not selected, but each warp can own a full 16x32
// panel. Reducing A reads at each dot pays for widening the common B fragment.
// PANELS: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 4]{{.*}}tilesPerWarp = [1, 2]{{.*}}>
// PANELS-LABEL: tt.func public @shared_b
// PANELS-COUNT-8: tt.dot {{.*}} -> tensor<32x128xf32, #[[$MMA]]>

// Two complete panels per axis are also profitable when all dot results share
// one elementwise epilogue. The same rule applies to FP16 and BF16.
// MULTI: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 2]{{.*}}tilesPerWarp = [1, 2]{{.*}}>
// MULTI-LABEL: tt.func public @shared_b
// MULTI-COUNT-8: tt.dot {{.*}} -> tensor<64x128xf32, #[[$MMA]]>

// An escaping dot result, insufficient reuse or WASP partitioning prevents
// changing the warp grid. Large accumulator tiles are not expanded either.
// ESCAPE: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// ESCAPE-LABEL: tt.func public @shared_b
// ESCAPE-COUNT-8: tt.dot {{.*}} -> tensor<64x128xf32, #[[$MMA]]>
// LARGE: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 4]{{.*}}>
// LARGE-LABEL: tt.func public @shared_b
// LARGE-COUNT-8: tt.dot {{.*}} -> tensor<256x256xf32, #[[$MMA]]>

// Too few users of the same load or insufficient vector width on A prevent
// moving warps from N to M. Disabling matrix-read layout selection also
// restores the default grid on every target.
// DEFAULT: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [1, 8]{{.*}}mmacLayout = 2}>
// DEFAULT-LABEL: tt.func public @shared_b
// DEFAULT-COUNT-8: tt.dot {{.*}} -> tensor<32x128xf32, #[[$MMA]]>

// All eight dots still share B but the narrower output has too few panels.
// NARROW: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 4]{{.*}}mmacLayout = 2}>
// NARROW-LABEL: tt.func public @shared_b
// NARROW-COUNT-8: tt.dot {{.*}} -> tensor<32x64xf32, #[[$MMA]]>

#out = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 64], warpsPerCTA = [8, 1], order = [1, 0]}>
#ak = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#bk = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 4], warpsPerCTA = [1, 8], order = [0, 1]}>
#a_dot = #ttg.dot_op<{opIdx = 0, parent = #out, kWidth = 0}>
#b_dot = #ttg.dot_op<{opIdx = 1, parent = #out, kWidth = 0}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx938"} {
  tt.func public @shared_b(
    %a0: tensor<32x64xbf16, #ak>, %a1: tensor<32x64xbf16, #ak>,
    %a2: tensor<32x64xbf16, #ak>, %a3: tensor<32x64xbf16, #ak>,
    %a4: tensor<32x64xbf16, #ak>, %a5: tensor<32x64xbf16, #ak>,
    %a6: tensor<32x64xbf16, #ak>, %a7: tensor<32x64xbf16, #ak>,
    %ptr: tensor<64x128x!tt.ptr<bf16>, #bk>,
    %other_ptr: tensor<64x128x!tt.ptr<bf16>, #bk>) -> tensor<32x128xf32, #out> {
    %raw_b = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #bk>
    %b = ttg.convert_layout %raw_b : tensor<64x128xbf16, #bk> -> tensor<64x128xbf16, #b_dot>
    %raw_other_b = tt.load %other_ptr : tensor<64x128x!tt.ptr<bf16>, #bk>
    %other_b = ttg.convert_layout %raw_other_b : tensor<64x128xbf16, #bk> -> tensor<64x128xbf16, #b_dot>
    %lhs0 = ttg.convert_layout %a0 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs1 = ttg.convert_layout %a1 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs2 = ttg.convert_layout %a2 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs3 = ttg.convert_layout %a3 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs4 = ttg.convert_layout %a4 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs5 = ttg.convert_layout %a5 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs6 = ttg.convert_layout %a6 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %lhs7 = ttg.convert_layout %a7 : tensor<32x64xbf16, #ak> -> tensor<32x64xbf16, #a_dot>
    %zero = arith.constant dense<0.0> : tensor<32x128xf32, #out>
    %r0 = tt.dot %lhs0, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r1 = tt.dot %lhs1, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r2 = tt.dot %lhs2, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r3 = tt.dot %lhs3, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r4 = tt.dot %lhs4, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r5 = tt.dot %lhs5, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r6 = tt.dot %lhs6, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %r7 = tt.dot %lhs7, %b, %zero : tensor<32x64xbf16, #a_dot> * tensor<64x128xbf16, #b_dot> -> tensor<32x128xf32, #out>
    %s0 = arith.addf %r0, %r1 : tensor<32x128xf32, #out>
    %s1 = arith.addf %r2, %r3 : tensor<32x128xf32, #out>
    %s2 = arith.addf %r4, %r5 : tensor<32x128xf32, #out>
    %s3 = arith.addf %r6, %r7 : tensor<32x128xf32, #out>
    %t0 = arith.addf %s0, %s1 : tensor<32x128xf32, #out>
    %t1 = arith.addf %s2, %s3 : tensor<32x128xf32, #out>
    %result = arith.addf %t0, %t1 : tensor<32x128xf32, #out>
    tt.return %result : tensor<32x128xf32, #out>
  }
}
