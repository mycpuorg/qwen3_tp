import os
import sys

os.environ.update({
    "NCCL_MIN_NCHANNELS": "1",
    "NCCL_MAX_NCHANNELS": "1",
    "NCCL_ALGO": "Ring",
    "NCCL_PROTO": "Simple",
    "NCCL_TREE_THRESHOLD": "0",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0",
})

_original_setitem = os.environ.__class__.__setitem__

def _filtered_setitem(self, key, value):
    if key == "NCCL_ALGO":
        print(f"[Deterministic] BLOCKED attempt to override {key}={value} (keeping Ring)", flush=True)
        return
    return _original_setitem(self, key, value)

os.environ.__class__.__setitem__ = _filtered_setitem
os.environ.setdefault("DETERMINISTIC_DEBUG", "1")

print("[Deterministic] NCCL env vars set: NCCL_ALGO=Ring, NCCL_MIN/MAX_NCHANNELS=1", flush=True)

import torch
import torch.distributed as dist
import functools

_call_count = 0
DEBUG = os.environ.get("DETERMINISTIC_DEBUG", "0") == "1"

def _deterministic_allreduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    global _call_count

    if not dist.is_initialized():
        return None

    world_size = dist.get_world_size(group)
    if world_size == 1:
        return None

    _call_count += 1
    rank = dist.get_rank(group)

    if DEBUG and rank == 0 and _call_count <= 20:
        print(f"[DetAllReduce #{_call_count}] shape={tuple(tensor.shape)}, dtype={tensor.dtype}", flush=True)

    if tensor.is_cuda:
        torch.cuda.synchronize()

    dist.reduce(tensor, dst=0, op=op, group=group)
    dist.broadcast(tensor, src=0, group=group)

    if tensor.is_cuda:
        torch.cuda.synchronize()

    return None

_original_all_reduce = dist.all_reduce

@functools.wraps(_original_all_reduce)
def _patched_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    return _deterministic_allreduce(tensor, op=op, group=group, async_op=async_op)

dist.all_reduce = _patched_all_reduce

try:
    import torch.distributed.distributed_c10d as c10d
    c10d.all_reduce = _patched_all_reduce
except:
    pass

print(f"[Deterministic] Patched torch.distributed.all_reduce (PID={os.getpid()})", flush=True)

if __name__ == "__main__":
    sys.argv = sys.argv[1:] if len(sys.argv) > 1 else []
    sys.argv.insert(0, "sglang.launch_server")
    import runpy
    runpy.run_module("sglang.launch_server", run_name="__main__")
