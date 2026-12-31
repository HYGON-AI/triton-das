#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TritonAMDGPUToLLVM/PatternTritonAMDGPUToLLVM.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "third_party/amd/lib/TritonAMDGPUToLLVM/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

using namespace mlir;
using namespace mlir::triton;
using mlir::LLVM::AMD::upcast4xMxfp8_HW;
using mlir::LLVM::AMD::upcast8xMxfp4_HW;
using mlir::LLVM::AMD::upcast8xMxfp4ToBf16_HCU;

namespace {
struct ScaledUpcastFp4OpPattern
    : ConvertOpToLLVMPattern<amdgpu::ScaledUpcastFp4Op> {
  ScaledUpcastFp4OpPattern(LLVMTypeConverter &typeConverter,
                          PatternBenefit benefit, bool useHcuFp4ToBf16)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        useHcuFp4ToBf16(useHcuFp4ToBf16) {}

  LogicalResult
  matchAndRewrite(amdgpu::ScaledUpcastFp4Op upcastOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = upcastOp.getLoc();
    auto elemType = upcastOp.getType().getElementType();

    auto inputVals = unpackLLElements(loc, adaptor.getInput(), rewriter);
    auto scaleVals = unpackLLElements(loc, adaptor.getScale(), rewriter);

    assert(inputVals.size() % 4 == 0);
    SmallVector<Value> results;
    results.reserve(inputVals.size() * 2);

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    for (int i = 0; i < inputVals.size(); i += 4) {
      Value scale = scaleVals[i * 2];
      SmallVector<Value, 4> packed;
      if (useHcuFp4ToBf16 && elemType.isBF16()) {
        packed = upcast8xMxfp4ToBf16_HCU(rewriter, loc, inputVals, i, scale,
                                        /*scaleInBf16Exponent=*/true);
      } else if (elemType.isF16()) {
        packed = upcast8xMxfp4_HW<ROCDL::CvtScaleF32PkF16Fp4Op>(
            rewriter, loc, inputVals, i, scale, /*useShiftedScale=*/true);
      } else {
        packed = upcast8xMxfp4_HW<ROCDL::CvtScaleF32PkBf16Fp4Op>(
            rewriter, loc, inputVals, i, scale, /*useShiftedScale=*/true);
      }
      for (Value pair : packed) {
        Value elements = b.bitcast(pair, vec_ty(elemType, 2));
        results.push_back(b.extract_element(elements, b.i32_val(0)));
        results.push_back(b.extract_element(elements, b.i32_val(1)));
      }
    }

    Value result = packLLElements(loc, getTypeConverter(), results, rewriter,
                                  upcastOp.getType());
    rewriter.replaceOp(upcastOp, result);
    return success();
  }

private:
  bool useHcuFp4ToBf16;
};

struct ScaledUpcastFp8OpPattern
    : ConvertOpToLLVMPattern<amdgpu::ScaledUpcastFp8Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(amdgpu::ScaledUpcastFp8Op upcastOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = upcastOp.getLoc();
    auto elemType = upcastOp.getType().getElementType();
    auto fp8ElemType = upcastOp.getInput().getType().getElementType();

    auto inputVals = unpackLLElements(loc, adaptor.getInput(), rewriter);
    auto scaleVals = unpackLLElements(loc, adaptor.getScale(), rewriter);

    assert(inputVals.size() % 4 == 0);
    assert(inputVals.size() == scaleVals.size());
    SmallVector<Value> results;
    results.reserve(inputVals.size());

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    for (int i = 0; i < inputVals.size(); i += 4) {
      SmallVector<Value, 2> v2i32 =
          elemType.isF16()
              ? (isa<Float8E4M3FNType>(fp8ElemType)
                     ? upcast4xMxfp8_HW<ROCDL::CvtScaleF32PkF16Fp8Op>(
                           rewriter, loc, inputVals, i, scaleVals[i],
                           /*useShiftedScale=*/true)
                     : upcast4xMxfp8_HW<ROCDL::CvtScaleF32PkF16Bf8Op>(
                           rewriter, loc, inputVals, i, scaleVals[i],
                           /*useShiftedScale=*/true))
              : (isa<Float8E4M3FNType>(fp8ElemType)
                     ? upcast4xMxfp8_HW<ROCDL::CvtScaleF32PkBf16Fp8Op>(
                           rewriter, loc, inputVals, i, scaleVals[i],
                           /*useShiftedScale=*/true)
                     : upcast4xMxfp8_HW<ROCDL::CvtScaleF32PkBf16Bf8Op>(
                           rewriter, loc, inputVals, i, scaleVals[i],
                           /*useShiftedScale=*/true));
      for (int j = 0; j < 2; j++) {
        Value elements = b.bitcast(v2i32[j], vec_ty(elemType, 2));
        results.push_back(b.extract_element(elements, b.i32_val(0)));
        results.push_back(b.extract_element(elements, b.i32_val(1)));
      }
    }

    Value result = packLLElements(loc, getTypeConverter(), results, rewriter,
                                  upcastOp.getType());
    rewriter.replaceOp(upcastOp, result);
    return success();
  }
};
} // anonymous namespace

void mlir::triton::AMD::populateScaledUpcastOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit, bool useHcuFp4ToBf16) {
  patterns.add<ScaledUpcastFp4OpPattern>(typeConverter, benefit, useHcuFp4ToBf16);
  patterns.add<ScaledUpcastFp8OpPattern>(typeConverter, benefit);
}
