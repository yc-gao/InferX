#include "inferx/engine/pass/BufferLoweringPass.h"

#include "inferx/ir/Operation.h"
#include "inferx/ir/Value.h"

namespace inferx {
namespace engine {

namespace {
class BufferedTensorValueImpl : public ir::BufferedTensorValue {
 public:
  using value_type = void;
  using pointer_type = value_type *;
  using deleter_type = std::function<void(pointer_type)>;
  using smart_pointer = std::unique_ptr<value_type, deleter_type>;

  using BufferedTensorValue::BufferedTensorValue;
  using BufferedTensorValue::GetBuf;

  void *GetBuf() override { return buf_.get(); }
  void SetBuf(smart_pointer buf) { buf_ = std::move(buf); }
  void SetBuf(void *buf, deleter_type deleter) {
    SetBuf(smart_pointer(buf, std::move(deleter)));
  }

 private:
  smart_pointer buf_;
};
}  // namespace

Status BufferLoweringPass::RunOnGraph(ir::Graph *graph) {
  // TODO: refactor
  graph->TopoSort();

  bool flag = false;
  for (ir::Value *val : graph->GetValues()) {
    if (typeid(*val) != typeid(ir::RankedTensorValue)) {
      continue;
    }
    flag = true;
    ir::RankedTensorValue *ranked_val =
        static_cast<ir::RankedTensorValue *>(val);

    BufferedTensorValueImpl *new_val =
        graph->CreateValue<BufferedTensorValueImpl>(ranked_val->GetName());
    new_val->SetDtype(ranked_val->GetDtype());
    new_val->SetShape(ranked_val->GetShape());

    // TODO: refactor, ref to inferx/kernel/NopKernel.cc
    if (ir::Operation *owner = val->GetOwner();
        owner &&
        (owner->GetType() == "Reshape" || owner->GetType() == "Flatten" ||
         owner->GetType() == "Squeeze" || owner->GetType() == "Unsqueeze")) {
      BufferedTensorValueImpl *prev_val =
          owner->GetInput<BufferedTensorValueImpl>(0);
      new_val->SetBuf(prev_val->GetBuf(), [](auto) {});
    } else {
      new_val->SetBuf(
          alloc_.allocate(ranked_val->GetByteSize()), [alloc = alloc_](auto p) {
            alloc.deallocate(reinterpret_cast<typename Alloc::pointer_type>(p));
          });
    }
    ReplaceWith(val, new_val);
  }

  if (flag) {
    graph->EliminateDeadNode();
  }
  return MakeStatus();
}

}  // namespace engine
}  // namespace inferx
