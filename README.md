## Report of Qwen3 Non-Determinism at higher TP (> 2)

```
docker run --rm -it --ipc=host --network=host --privileged --shm-size 32G -e DO_NOT_TRACK=1 -e SGLANG_DG_CACHE_DIR=/data/.cache/deep_gemm -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 --device=/dev/kfd --device=/dev/dri --group-add video --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined -e HIP_FORCE_DEV_KERNARG=1 -v $HOME/dockerx:/dockerx -v /data:/data -v /data/.cache/huggingface:/root/.cache/huggingface -v /data/.cache:/root/.cache -p 30000:30000 lmsysorg/sglang:v0.5.3-rocm700-mi35x
cd sglang/
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --attention-backend triton --mem-fraction-static 0.7 --host 0.0.0.0 --port 30000 --enable-deterministic-inference --disable-radix-cache --tp 8 &
python3 -m sglang.test.test_deterministic --test-mode mixed
# Testing Trial 50 with batch size 50, number of prompt 1: 2, number of prompt 2: 43, number of long prompt: 5
# Prompt 1: total samples: 561, Unique samples: 26
# Prompt 2: total samples: 503, Unique samples: 10
# Long prompt: total samples: 211, Unique samples: 2
python3 -m sglang.test.test_deterministic --test-mode prefix
# Testing Trial 50 with batch size 50, # prefix length 1: 12, # prefix length 511: 15, # prefix length 2048: 12, # prefix length 4097: 11,
# Prompt 0 with prefix length 1: total samples: 339, Unique samples: 15
# Prompt 1 with prefix length 511: total samples: 321, Unique samples: 21
# Prompt 2 with prefix length 2048: total samples: 310, Unique samples: 56
# Prompt 3 with prefix length 4097: total samples: 305, Unique samples: 14
```


