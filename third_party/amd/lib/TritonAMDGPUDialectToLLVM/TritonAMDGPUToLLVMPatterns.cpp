#include "third_party/amd/include/TritonAMDGPUToLLVM/PatternTritonAMDGPUToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"

namespace mlir::triton::AMD {
void populateTritonAMDGPUToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                        RewritePatternSet &patterns,
                                        PatternBenefit benefit,
                                        bool useHcuFp4ToBf16) {
  populateExtractSliceOpToLLVMPatterns(typeConverter, patterns, benefit);
  populateInThreadTransposeOpToTTGPatterns(patterns, benefit);
  populateConcatOpToLLVMPatterns(typeConverter, patterns, benefit);
  populateScaledUpcastOpToLLVMPatterns(typeConverter, patterns, benefit,
                                      useHcuFp4ToBf16);
}
} // namespace mlir::triton::AMD
