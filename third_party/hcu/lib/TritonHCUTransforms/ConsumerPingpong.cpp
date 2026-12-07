#include "TritonHCU/Passes.h"
#include "TritonHCU/WaspSplitPlan.h"

#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tritonhcu-consumer-pingpong"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "]: " << X << "\n")

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
namespace hcu = mlir::triton::HCU;

namespace mlir {
#define GEN_PASS_DEF_TRITONHCUCONSUMERPINGPONG
#include "TritonHCU/Passes.h.inc"
} // namespace mlir

namespace {

// Shared execution barrier used as AMD BlockPingpong's gpu.barrier +
// cond_barrier. ConvertWarpSpecializeToLLVM rewrites ops with this attr to
// one ebarrier ID counted across both MMA consumer groups.
static void insertClusterBarrier(OpBuilder &b, Location loc) {
  ROCDL::SchedBarrier::create(b, loc, /*mask=*/0);
  auto bar = ROCDL::SBarrierOp::create(b, loc);
  bar->setAttr(hcu::kConsumerPingpongBarrierAttrName, b.getUnitAttr());
}

static void insertConditionalClusterBarrier(OpBuilder &b, Location loc,
                                            Value condition) {
  auto ifOp = scf::IfOp::create(b, loc, condition, /*withElseRegion=*/false);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(&ifOp.getThenRegion().front());
  insertClusterBarrier(b, loc);
}

static bool isPingpongBarrier(Operation *op) {
  return op && isa<ROCDL::SBarrierOp>(op) &&
         op->hasAttr(hcu::kConsumerPingpongBarrierAttrName);
}

// Transform one consumer K-loop into Memory |BAR| Dot |BAR| clusters and
// wrap the dot with s_setprio so the other consumer cannot interrupt the
// matrix pipe. Requires the dot to be a direct child of the for-body.
static LogicalResult pingpongConsumerLoop(scf::ForOp forOp, bool isTail,
                                          bool isMain) {
  SmallVector<Operation *> dots;
  for (Operation &op : *forOp.getBody()) {
    if (isa<DotOpInterface>(&op))
      dots.push_back(&op);
  }
  if (dots.size() != 1) {
    LDBG("skip loop: expected exactly 1 direct-body dot, found "
         << dots.size());
    return success();
  }
  Operation *dot = dots.front();
  if (isPingpongBarrier(dot->getPrevNode()))
    return success();

  OpBuilder b(forOp);
  Location loc = dot->getLoc();

  // MMA_tail waits here so its first in-loop barrier meets MMA_main's first
  // cluster barrier — same trick as BlockPingpong::addAsymmetricSyncToLoop.
  // Guard it for an empty loop, where MMA_main has no matching barrier.
  if (isTail) {
    b.setInsertionPoint(forOp);
    Value nonEmpty = arith::CmpIOp::create(
        b, forOp.getLoc(), arith::CmpIPredicate::slt, forOp.getLowerBound(),
        forOp.getUpperBound());
    insertConditionalClusterBarrier(b, forOp.getLoc(), nonEmpty);
  }

  b.setInsertionPoint(dot);
  insertClusterBarrier(b, loc);
  ROCDL::SetPrioOp::create(b, loc, /*priority=*/1);

  b.setInsertionPointAfter(dot);
  ROCDL::SetPrioOp::create(b, loc, /*priority=*/0);
  if (isTail) {
    // Do not rendezvous after the last dot. Previously that barrier matched a
    // main-consumer barrier placed immediately after the loop, forcing both
    // consumers to meet before their independent C stores. For non-final
    // iterations it still matches MMA_main's next pre-dot barrier.
    Value nextIv = arith::AddIOp::create(b, loc, forOp.getInductionVar(),
                                        forOp.getStep());
    Value hasNext = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::slt, nextIv, forOp.getUpperBound());
    insertConditionalClusterBarrier(b, loc, hasNext);
  } else {
    insertClusterBarrier(b, loc);
  }

  LDBG("staggered consumer loop (tail=" << isTail << ", main=" << isMain
                                        << ")");
  return success();
}

static LogicalResult
pingpongMmaPartition(Region *partition, bool isTail, bool isMain) {
  SmallVector<scf::ForOp> loops;
  partition->walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
  for (scf::ForOp forOp : loops) {
    if (failed(pingpongConsumerLoop(forOp, isTail, isMain)))
      return failure();
  }
  return success();
}

// Use per-buffer admission gates instead of consumer-only execution barriers.
// The existing FULL/EMPTY protocol still owns data readiness and LDS lifetime.
static Value capturedValue(Value value, WarpSpecializeOp ws) {
  if (auto arg = dyn_cast<BlockArgument>(value))
    for (Region *partition : ws.getPartitionRegions())
      if (arg.getOwner() == &partition->front())
        return ws.getExplicitCaptures()[arg.getArgNumber()];
  return value;
}

static bool sameLoopValue(Value a, Value b, scf::ForOp lhs, scf::ForOp rhs,
                          WarpSpecializeOp ws, unsigned depth = 0) {
  a = capturedValue(a, ws);
  b = capturedValue(b, ws);
  if (a == b)
    return true;
  if (depth > 12)
    return false;
  APInt ca, cb;
  if (matchPattern(a, m_ConstantInt(&ca)) &&
      matchPattern(b, m_ConstantInt(&cb)))
    return ca == cb;
  auto aa = dyn_cast<BlockArgument>(a);
  auto bb = dyn_cast<BlockArgument>(b);
  if (aa || bb)
    return aa && bb && aa.getOwner() == lhs.getBody() &&
           bb.getOwner() == rhs.getBody() &&
           aa.getArgNumber() == bb.getArgNumber();
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  if (!x || !y || x->getName() != y->getName() ||
      x->getName().getDialectNamespace() != "arith" ||
      x->getAttrs() != y->getAttrs() ||
      x->getNumOperands() != y->getNumOperands())
    return false;
  return llvm::all_of(llvm::zip(x->getOperands(), y->getOperands()),
                      [&](auto pair) {
    return sameLoopValue(std::get<0>(pair), std::get<1>(pair), lhs, rhs, ws,
                         depth + 1);
  });
}

static void staggerNativeConsumers(WarpSpecializeOp ws,
                                    const hcu::WaspTopology &topo) {
  // Other topologies keep their existing native synchronization protocol.
  if (topo.getKind() != hcu::WaspTopoKind::OnePTwoC)
    return;
  SmallVector<scf::ForOp> loops;
  SmallVector<ROCDL::HCUAbarrierInvOp> invalidations;
  for (Region *partition : ws.getPartitionRegions()) {
    SmallVector<scf::ForOp> found;
    partition->walk([&](scf::ForOp loop) { found.push_back(loop); });
    if (found.size() != 1)
      return;
    loops.push_back(found.front());
    ROCDL::HCUAbarrierInvOp first;
    partition->walk([&](ROCDL::HCUAbarrierInvOp op) {
      if (!first)
        first = op;
    });
    invalidations.push_back(first);
  }
  if (!invalidations[1] || !invalidations[2])
    return;

  SmallVector<ROCDL::HCUAbarrierInitOp> inits;
  llvm::SmallBitVector used(16);
  bool valid = true;
  ws->getParentOp()->walk([&](ROCDL::HCUAbarrierInitOp init) {
    APInt id;
    if (init->getBlock() != ws->getBlock() ||
        !init->isBeforeInBlock(ws.getOperation()) ||
        !matchPattern(init->getOperand(0), m_ConstantInt(&id)) ||
        id.isNegative() || id.getZExtValue() >= 16 ||
        used.test(id.getZExtValue())) {
      valid = false;
      return;
    }
    used.set(id.getZExtValue());
    inits.push_back(init);
  });
  // Match the compiler's two-slot A/B pipeline before changing any IR.
  if (!valid || inits.size() != 8 || used.find_first_unset() != 8)
    return;
  unsigned gateBase = 8;
  for (unsigned idx = 0; idx < loops.size(); ++idx) {
    auto loop = loops[idx];
    if (loop.getInitArgs().size() < 4 ||
        !matchPattern(loop.getInitArgs()[2], m_Zero()) ||
        !matchPattern(loop.getInitArgs()[3], m_Zero()))
      return;
    if (idx &&
        (!sameLoopValue(loops[0].getLowerBound(), loop.getLowerBound(),
                        loops[0], loop, ws) ||
         !sameLoopValue(loops[0].getUpperBound(), loop.getUpperBound(),
                        loops[0], loop, ws) ||
         !sameLoopValue(loops[0].getStep(), loop.getStep(), loops[0], loop, ws)))
      return;
    if (idx)
      for (unsigned state : {2u, 3u})
        if (!sameLoopValue(loops[0].getBody()->getTerminator()->getOperand(state),
                           loop.getBody()->getTerminator()->getOperand(state),
                           loops[0], loop, ws))
          return;
  }

  SmallVector<ROCDL::HCUAbarrierArriveOp> publications;
  for (Operation &op : *loops[0].getBody())
    if (auto arrive = dyn_cast<ROCDL::HCUAbarrierArriveOp>(op))
      publications.push_back(arrive);
  if (publications.size() != 2)
    return;
  Value fullId = publications.back()->getOperand(0);
  auto add = fullId.getDefiningOp<arith::AddIOp>();
  APInt base, stride;
  if (!add || !matchPattern(add.getRhs(), m_ConstantInt(&base)))
    return;
  auto mul = add.getLhs().getDefiningOp<arith::MulIOp>();
  if (!mul || !matchPattern(mul.getRhs(), m_ConstantInt(&stride)) ||
      stride != 2 || mul.getLhs() != loops[0].getRegionIterArgs()[2] ||
      base.isNegative() || base.getZExtValue() != 5)
    return;
  SmallVector<Operation *> dots;
  SmallVector<ROCDL::HCUAbarrierTryWaitOp> waits;
  for (unsigned idx : {1u, 2u}) {
    SmallVector<Operation *> foundDots;
    SmallVector<ROCDL::HCUAbarrierTryWaitOp> foundWaits;
    for (Operation &op : *loops[idx].getBody()) {
      if (isa<DotOpInterface>(&op))
        foundDots.push_back(&op);
      if (auto wait = dyn_cast<ROCDL::HCUAbarrierTryWaitOp>(op))
        foundWaits.push_back(wait);
    }
    if (foundDots.size() != 1 || foundWaits.size() != 2 ||
        !sameLoopValue(fullId, foundWaits.back().getOperand(0), loops[0],
                       loops[idx], ws) ||
        foundWaits.back().getOperand(1) != loops[idx].getRegionIterArgs()[3])
      return;
    dots.push_back(foundDots.front());
    waits.push_back(foundWaits.back());
  }

  OpBuilder b(ws);
  Location loc = ws.getLoc();
  for (unsigned slot = 0; slot < 2; ++slot) {
    ROCDL::HCUAbarrierInitOp::create(b, loc, gateBase + 2 * slot,
                                     topo.getTotalLoadWarps());
    ROCDL::HCUAbarrierInitOp::create(b, loc, gateBase + 2 * slot + 1,
                                     topo.getPartitionWarps(1));
  }
  auto gateId = [&](Value readyId, unsigned offset) -> Value {
    Value delta = arith::ConstantIntOp::create(
        b, loc, gateBase + offset - base.getZExtValue(), 32);
    return arith::AddIOp::create(b, loc, readyId, delta);
  };
  b.setInsertionPointAfter(publications.back());
  ROCDL::HCUAbarrierArriveOp::create(b, loc, gateId(fullId, 0), 1);
  for (unsigned idx = 0; idx < 2; ++idx) {
    b.setInsertionPoint(waits[idx]);
    ROCDL::HCUAbarrierTestWaitOp::create(
        b, loc, gateId(waits[idx].getOperand(0), idx), waits[idx].getOperand(1));
    b.setInsertionPoint(dots[idx]);
    ROCDL::SetPrioOp::create(b, loc, 1);
    b.setInsertionPointAfter(dots[idx]);
    ROCDL::SetPrioOp::create(b, loc, 0);
    if (idx == 0)
      ROCDL::HCUAbarrierArriveOp::create(
          b, loc, gateId(waits[idx].getOperand(0), 1), 1);
    // Existing lowering inserts the CTA teardown join before invalidation.
    b.setInsertionPoint(invalidations[idx + 1]);
    for (unsigned id = gateBase; id < gateBase + 4; ++id)
      ROCDL::HCUAbarrierInvOp::create(b, loc, id);
  }
}

} // namespace

namespace mlir {

class ConsumerPingpongPass
    : public impl::TritonHCUConsumerPingpongBase<ConsumerPingpongPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    WalkResult result = mod.walk([&](WarpSpecializeOp wsOp) {
      // Partition assignment is complete: use the actual op, not the request.
      auto topo = hcu::WaspTopology::get(wsOp.getPartitionNumWarpsAttr());
      if (!topo) {
        wsOp.emitError("invalid HCU WASP partitionNumWarps");
        return WalkResult::interrupt();
      }
      if (!topo->hasSplitConsumers())
        return WalkResult::advance();
      if (disableEbarrier) {
        staggerNativeConsumers(wsOp, *topo);
        return WalkResult::advance();
      }
      for (auto [idx, partition] :
           llvm::enumerate(wsOp.getPartitionRegions())) {
        if (!topo->isMmaPartition(idx))
          continue;
        if (failed(pingpongMmaPartition(partition, topo->isMmaTailPartition(idx),
                                        topo->isMmaMainPartition(idx))))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace mlir
