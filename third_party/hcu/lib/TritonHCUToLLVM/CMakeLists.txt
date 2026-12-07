set(TRITON_HCU_INCLUDE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/amd/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/hcu/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../../amd/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../../hcu/include
    )

add_triton_library(TritonHCUToLLVM
  TritonHCUToLLVM.cpp
  ConvertLayoutOpToLLVM.cpp
  DotOpToLLVM/MMAC.cpp
  DotOpToLLVMHCU.cpp
  ElementwiseOpToLLVM.cpp
  Fp4ToFpOpToLLVM.cpp
  DsReadM.cpp
  BufferLdsLocalLoadLowering.cpp
  BufferLdsAddress.cpp
  MlsOpToLLVM.cpp
  WaitCntHCUUtility.cpp
  ConvertWarpSpecializeToLLVM.cpp
  DisableEbarrier.cpp
  AllocateScaleBuffer.cpp
  ScaleMembar.cpp

  DEPENDS
  TritonHCUPassesIncGen
  TritonHCUConversionPassIncGen
  TritonAMDGPUConversionPassIncGen
  LLVMIRIncGen

  LINK_LIBS PUBLIC
  TritonHCUTransforms
  TritonGPUToLLVM
  TritonAMDGPUIR
  LLVMCore
  LLVMPasses
  LLVMSupport
)

target_include_directories(TritonHCUToLLVM PRIVATE ${TRITON_HCU_INCLUDE_DIRS})
target_include_directories(TritonHCUToLLVM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/amd/lib/TritonAMDGPUToLLVM)
target_include_directories(TritonHCUToLLVM PRIVATE ${PROJECT_BINARY_DIR}/third_party/amd/lib/TritonAMDGPUToLLVM)
