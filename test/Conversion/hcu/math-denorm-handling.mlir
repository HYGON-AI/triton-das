// Modified by Hygon Information Technology Co., Ltd., 2026.
// RUN: triton-opt %s -split-input-file --convert-triton-hcu-to-llvm="arch=gfx938 ftz=True" | FileCheck %s --check-prefixes=COMMON,FTZ
// RUN: triton-opt %s -split-input-file --convert-triton-hcu-to-llvm="arch=gfx938 ftz=False" | FileCheck %s --check-prefixes=COMMON,NO_FTZ
// RUN: triton-opt %s -split-input-file --convert-triton-hcu-to-llvm="arch=gfx946 ftz=True" | FileCheck %s --check-prefixes=COMMON,FTZ
// RUN: triton-opt %s -split-input-file --convert-triton-hcu-to-llvm="arch=gfx946 ftz=False" | FileCheck %s --check-prefixes=COMMON,NO_FTZ

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @sqrt_rn
  // COMMON-NOT: llvm.call
  // COMMON: llvm.intr.sqrt
  // COMMON-NOT: llvm.intr.fma
  // COMMON: llvm.return
  tt.func public @sqrt_rn(%x: tensor<64xf32, #blocked>) {
    %r = tt.precise_sqrt %x : tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @rsqrt
  // FTZ: llvm.call @llvm.amdgcn.rsq.f32
  // NO_FTZ: llvm.call @__ocml_rsqrt_f32
  tt.func public @rsqrt(%x: tensor<64xf32, #blocked>) {
    %r = math.rsqrt %x : tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @sqrt
  // FTZ-NOT: llvm.select
  // FTZ: llvm.call @llvm.amdgcn.sqrt.f32
  // NO_FTZ: %[[SCALED:.*]] = llvm.select
  // NO_FTZ: llvm.call @llvm.amdgcn.sqrt.f32(%[[SCALED]])
  tt.func public @sqrt(%x: tensor<64xf32, #blocked>) {
    %r = math.sqrt %x : tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @log2_f32
  // FTZ-NOT: llvm.fcmp "ogt"
  // FTZ-NOT: llvm.select
  // FTZ-NOT: llvm.fadd
  // FTZ-NOT: __ocml_log2_f32
  // FTZ: llvm.call @llvm.amdgcn.log.f32
  // FTZ-NOT: llvm.fadd
  // FTZ-NOT: llvm.select
  // NO_FTZ-NOT: __ocml_log2_f32
  // NO_FTZ: llvm.fcmp "ogt"
  // NO_FTZ: llvm.fmul
  // NO_FTZ-NEXT: %[[SCALED:.*]] = llvm.select
  // NO_FTZ-NEXT: llvm.call @llvm.amdgcn.log.f32(%[[SCALED]])
  // NO_FTZ: llvm.fadd
  // NO_FTZ-NEXT: llvm.select
  tt.func public @log2_f32(%x: tensor<64xf32, #blocked>) {
    %r = math.log2 %x : tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @log_f32
  // FTZ-NOT: llvm.fcmp "ogt"
  // FTZ-NOT: llvm.select
  // FTZ-NOT: __ocml_log_f32
  // FTZ: llvm.call @llvm.amdgcn.log.f32
  // FTZ-NOT: llvm.fadd
  // FTZ-NOT: llvm.select
  // FTZ: llvm.fmul
  // NO_FTZ-NOT: __ocml_log_f32
  // NO_FTZ: llvm.fcmp "ogt"
  // NO_FTZ: llvm.fmul
  // NO_FTZ-NEXT: %[[SCALED:.*]] = llvm.select
  // NO_FTZ-NEXT: llvm.call @llvm.amdgcn.log.f32(%[[SCALED]])
  // NO_FTZ: llvm.fadd
  // NO_FTZ-NEXT: llvm.select
  // NO_FTZ: llvm.fmul
  tt.func public @log_f32(%x: tensor<64xf32, #blocked>) {
    %r = math.log %x : tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @log2_f64
  // COMMON-NOT: llvm.amdgcn.log
  // COMMON: llvm.call @__ocml_log2_f64
  tt.func public @log2_f64(%x: tensor<64xf64, #blocked>) {
    %r = math.log2 %x : tensor<64xf64, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: llvm.func @log_f64
  // COMMON-NOT: llvm.amdgcn.log
  // COMMON: llvm.call @__ocml_log_f64
  tt.func public @log_f64(%x: tensor<64xf64, #blocked>) {
    %r = math.log %x : tensor<64xf64, #blocked>
    tt.return
  }
}
