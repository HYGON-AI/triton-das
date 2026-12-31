// RUN: triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-hcu-to-llvm='arch=gfx946' | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-hcu-to-llvm='arch=gfx948' | FileCheck %s

// CHECK: module attributes {
// CHECK-SAME: ttg.shared = 126976 : i32
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked_bf16 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func internal @raw_lds_exact_size
  // CHECK: rocdl.ds.read.matrix.format {{.*}}[0, 2, 2, 1, 0] : <3> -> vector<8xbf16>
  tt.func private @raw_lds_exact_size() -> tensor<512xbf16, #blocked_bf16> {
    %raw_buf = ttg.local_alloc {alignment = 128 : i32} : () -> !ttg.memdesc<126976xi8, #shared, #ttg.shared_memory, mutable>
    %data = amdg.hcu_ds_read_matrix %raw_buf offset = 0 transpose = false element = 2 row = 2 col = 1 alt = 0 : !ttg.memdesc<126976xi8, #shared, #ttg.shared_memory, mutable> -> tensor<512xbf16, #blocked_bf16>
    tt.return %data : tensor<512xbf16, #blocked_bf16>
  }
}

// -----

// CHECK: module attributes {
// CHECK-SAME: ttg.shared = 126976 : i32
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked_bf16 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func internal @raw_lds_native_reuse
  tt.func private @raw_lds_native_reuse() -> (tensor<512xbf16, #blocked_bf16>, tensor<512xbf16, #blocked_bf16>) {
    %raw_buf = ttg.local_alloc {alignment = 128 : i32} : () -> !ttg.memdesc<126976xi8, #shared, #ttg.shared_memory, mutable>
    %d0 = amdg.hcu_ds_read_matrix %raw_buf offset = 0 transpose = false element = 2 row = 2 col = 1 alt = 0 : !ttg.memdesc<126976xi8, #shared, #ttg.shared_memory, mutable> -> tensor<512xbf16, #blocked_bf16>
    %other = ttg.local_alloc : () -> !ttg.memdesc<4096xi8, #shared, #ttg.shared_memory, mutable>
    %d1 = amdg.hcu_ds_read_matrix %other offset = 0 transpose = false element = 2 row = 2 col = 1 alt = 0 : !ttg.memdesc<4096xi8, #shared, #ttg.shared_memory, mutable> -> tensor<512xbf16, #blocked_bf16>
    tt.return %d0, %d1 : tensor<512xbf16, #blocked_bf16>, tensor<512xbf16, #blocked_bf16>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked_bf16 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#blocked_i32 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#blocked_i8 = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#blocked_vec = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func internal @wait_vmcnt_ops
  // CHECK: rocdl.s.waitcnt
  // CHECK: rocdl.s.waitcnt
  tt.func private @wait_vmcnt_ops() {
    amdg.memory_counter_wait load(0)
    amdg.memory_counter_wait load(2)
    tt.return
  }

  // CHECK-LABEL: llvm.func internal @ds_read_matrix_formats_and_dynamic_offset
  // CHECK: rocdl.ds.read.matrix.format {{.*}}[0, 2, 2, 1, 0] : <3> -> vector<8xbf16>
  // CHECK: llvm.getelementptr {{.*}} : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
  // CHECK: rocdl.ds.read.matrix.trans.format {{.*}}[0, 3, 1, 1, 0] : <3> -> vector<4xi32>
  // CHECK: rocdl.ds.read.matrix.trans.format {{.*}}[256, 1, 2, 2, 0] : <3> -> vector<4xi32>
  tt.func private @ds_read_matrix_formats_and_dynamic_offset(%byte_offset: i32) -> (tensor<512xbf16, #blocked_bf16>, tensor<256xi32, #blocked_i32>, tensor<1024xi8, #blocked_i8>) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4096xi8, #shared, #ttg.shared_memory, mutable>
    %0 = amdg.hcu_ds_read_matrix %buf offset = 0 transpose = false element = 2 row = 2 col = 1 alt = 0 : !ttg.memdesc<4096xi8, #shared, #ttg.shared_memory, mutable> -> tensor<512xbf16, #blocked_bf16>
    %1 = amdg.hcu_ds_read_matrix %buf[%byte_offset] offset = 0 transpose = true element = 3 row = 1 col = 1 alt = 0 : !ttg.memdesc<4096xi8, #shared, #ttg.shared_memory, mutable> -> tensor<256xi32, #blocked_i32>
    %2 = amdg.hcu_ds_read_matrix %buf offset = 256 transpose = true element = 1 row = 2 col = 2 alt = 0 : !ttg.memdesc<4096xi8, #shared, #ttg.shared_memory, mutable> -> tensor<1024xi8, #blocked_i8>
    tt.return %0, %1, %2 : tensor<512xbf16, #blocked_bf16>, tensor<256xi32, #blocked_i32>, tensor<1024xi8, #blocked_i8>
  }

  // CHECK-LABEL: llvm.func internal @ds_bpermute_scalar_and_tensor
  // CHECK: llvm.shl
  // CHECK: rocdl.ds_bpermute
  // CHECK: llvm.shl
  // CHECK: rocdl.ds_bpermute
  // CHECK: llvm.shl
  // CHECK: rocdl.ds_bpermute
  tt.func private @ds_bpermute_scalar_and_tensor(
      %lane: i32, %vi: i32, %vf: f32,
      %vlanes: tensor<64xi32, #blocked_vec>,
      %vvf: tensor<64xf32, #blocked_vec>) -> (i32, f32, tensor<64xf32, #blocked_vec>) {
    %0 = amdg.hcu_ds_bpermute %lane, %vi : i32, i32
    %1 = amdg.hcu_ds_bpermute %lane, %vf : i32, f32
    %2 = amdg.hcu_ds_bpermute %vlanes, %vvf : tensor<64xi32, #blocked_vec>, tensor<64xf32, #blocked_vec>
    tt.return %0, %1, %2 : i32, f32, tensor<64xf32, #blocked_vec>
  }
}
