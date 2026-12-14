# HCU Perf Kernels
This directory contains customized/tuned/experimental kernels for HCU GPUs.

## attention

TBD

## gemm

TBD

## rmsnorm.py

Kernel that implements RMS Norm over a row of tensor.

## layernorm.py

Kernel that implements Layer Normalization over a row on tensor.

## mhc.py

Kernel that implements the DeepSeek-V4.1 mHC prefill mix stats: three bf16 weight
parts projected in a single pass over the activations, with the row sum of squares
on the same load, then sinkhorn on the resulting ``[M, 24]`` mix.
