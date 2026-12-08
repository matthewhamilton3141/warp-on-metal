// Two entry points into PyTorch's MPS stream, for warp_metal.torch_interop:
//   wm_torch_queue()   the id<MTLCommandQueue> PyTorch encodes into (its current stream's)
//   wm_torch_commit()  commit PyTorch's pending command buffer without waiting for it
// With both libraries on one queue, committing is enough to order their work: command buffers on a
// queue run in commit order. Built on first use by torch_interop._load_bridge() against the installed
// torch's headers; any build or load failure just keeps the slower CPU-wait ordering.
#include <ATen/mps/MPSStream.h>

extern "C" {

void* wm_torch_queue(void) {
    return (__bridge void*)at::mps::getCurrentMPSStream()->commandQueue();
}

void wm_torch_commit(void) {
    at::mps::getCurrentMPSStream()->synchronize(at::mps::SyncType::COMMIT);
}

}
