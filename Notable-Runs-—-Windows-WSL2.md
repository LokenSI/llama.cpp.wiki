Reproduction of [GenerelSchwerz's Notable Runs](https://github.com/GenerelSchwerz/llama.cpp/wiki/Notable-Runs)
on Windows, through WSL2 and Docker Desktop, on `UD-IQ3_XXS`.

Written in the shape of the entry it reproduces so the two can be read side by side. Same fork,
same request, same measurement script; a different OS, a different quant, and one patch — without
which this machine ran the experts on the CPU at 17–20 tok/s for two days.

These are single measured runs, not averages, not guarantees, and not an A/B speedup claim. Every
number is one row of [`wsl2/results/runs.tsv`](https://github.com/LokenSI/llama.cpp/blob/moe-cache-wsl2/wsl2/results/runs.tsv)
with its full server log beside it.

**Setup guide:** [`wsl2/README.md`](https://github.com/LokenSI/llama.cpp/tree/moe-cache-wsl2/wsl2)

## Measured results

The wiki's exact `request.json` (158 prompt tokens, 1024 completion, temperature 1.0, top_p 0.95,
top_k 20), sent to a **cold** server as its first request, through the wiki's `measure.py`:

| | this box (WSL2) | the wiki (CachyOS) |
|---|---|---|
| Quant | Unsloth **UD-IQ3_XXS** | Unsloth UD-Q3_K_XL |
| Decode | **47.63 tok/s** | 47.00 tok/s |
| Prefill | 73.91 tok/s | 95.31 tok/s |
| GPU loaded / peak | 14,774 / 15,126 MiB | 13,908 / 14,384 MiB |
| Min. available RAM during the run | 10,172 MiB | 2,290 MiB |
| Expert cache slots / threads | 96 / 16 | 80 / 12 |
| Grouped decode | `registered=48 covered=48`, `fallback=0` | same |
| Content SHA-256 (first 8) | `2439fe7f` | different quant, different bytes |

The same server **warm**, over 20 back-to-back requests (`cache_prompt: false`): decode
**52.6–53.2 tok/s**, prefill 166–173 tok/s, the same content hash all 20 times, every per-request
counter line `fallback=0 rollback=0 prepare_error=0 finish_error=0`, VRAM flat at 15,127 MiB,
available RAM never under 10,156 MiB.

The cold row is the comparable one. The warm row is what daily use feels like.

On the wiki's own quant, `UD-Q3_K_XL`, this box gets **25.1 tok/s** with the expert cache engaged
and the output hash matching the wiki's (`b6f509be`) — the computation is identical, the path is
not.

## Test machine

- **GPU:** RTX 5070 Ti, 16 GB — also the display GPU (the CPU has no iGPU), so ~1.1 GB is
  Windows' and the usable ceiling is ~15,300 MiB device-wide
- **CPU:** Intel Core i7-14700F, 28 threads
- **RAM:** 64 GB DDR5-6000; the WSL2 VM is given 60 GiB
- **OS:** Windows 11 → WSL2 (kernel 6.6.87) → Docker Desktop with the NVIDIA runtime
- **Storage:** model on an ext4 vhdx mounted at `/mnt/wsl/llama-models`. Through 9p/drvfs the
  same shard reads at 265 MB/s; through the vhdx, 3,800 MB/s — **14.3x**, and the single largest
  quality-of-life change in the whole setup
- **Source:** `moe-cache` at `b46f7f7a4` (the wiki's commit) + the pinned-budget patch, built with
  `GGML_CUDA_NCCL=OFF` (single GPU) and otherwise the wiki's flags

## What was wrong on WSL2

Every early run printed `moe-cache-experts: tensors=0`, 666% CPU in `docker stats`, GPU 19% busy,
7 GB VRAM. The experts were executing on the **CPU backend**. Visible only at `-lv 5`:

```
ggml_cuda_moe_cached_pinned_malloc: failed to allocate 53237.50 MiB of pinned memory: out of memory
CPU model buffer size = 53237.50 MiB
```

The fork allocates the whole expert source with **one** `cudaMallocHost`. WSL2 caps pinned memory
at ~80% of the VM's RAM — 47.0 GiB measured here, the same through `cudaHostRegister`, scaling
with VM size — so a 60 GiB VM cannot pin the 52 GiB Q3_K_XL source however it is asked. On
failure the fallback hands back a plain CPU buffer type, and ggml's scheduler then quietly runs
the experts on the CPU. The INFO lines that would show this are hidden at the wiki's `-lv 3`
(INFO maps to verbosity 4 in this build).

The patch keeps the *cached* buffer type on the pageable fallback, splits the source into chunks
(`GGML_CUDA_MOE_SOURCE_CHUNK_MIB`), and pins chunks until a budget is spent
(`GGML_CUDA_MOE_PINNED_BUDGET_MIB`). Unset knobs preserve upstream behaviour.

## Why the quant had to change

Grouped decode builds a plan certificate over all 48 MoE layers, and one layer whose expert
source is not pinned makes the *whole* graph fall back — `covered=0`, and 13.8 s of a 40 s decode
in route-id device-to-host syncs. That is the 25 tok/s Q3_K_XL number: correct output, half the
speed. Measured directly: `UD-IQ3_XXS` with one 2 GiB chunk deliberately left pageable also drops,
to 25.9 tok/s.

`UD-IQ3_XXS`'s expert source is **46,375 MiB**, which pins in full under the 47.0 GiB cap with the
497 MiB host buffer beside it, and gets `covered=48/48`. That is the entire reason for the quant
choice. It is not a quality preference, and the daily-use quality of a 3-bit quant is the open
question this write-up does not answer.

## RAM and VRAM budget

- Pinned: 46,375 MiB of expert source; container RSS 47.1 GiB steady through the 20-request soak
- Available RAM never below ~10.1 GiB with IQ3_XXS (3.2 GiB with Q3_K_XL)
- VRAM: 3,816 MiB dense weights + expert cache (~90.6 MiB per slot) + KV. KV is cheap on this
  architecture — 12 full-attention layers with 2 KV heads plus the DSA indexer, the other 36
  recurrent with a fixed 113 MiB state — **~17.5 MiB per 1k tokens at q8_0**, so 64k context costs
  about 1.2 GB
- Two measured profiles under the 15,300 MiB ceiling: cache 96 / ctx 12k → 15,127 peak, 47.6
  tok/s; cache 80 / ctx 64k → 14,889 peak, 44.5 tok/s (the daily-use profile)

One cache slot costs 90.6 MiB and buys 5.2k tokens of context. The 47.6 / 44.5 / 35.8 curve for
cache 96 / 80 / 64 was measured at ctx 12288; on a 64k prompt, twenty extra slots were worth one
tok/s. Size for short-prompt throughput — at long context, buy context instead.

## Credit

The fork, the expert-cache design, the method and the tuning notes are
[GenerelSchwerz](https://github.com/GenerelSchwerz/llama.cpp)'s. This entry adds the WSL2 finding
and the patch, which is offered back as a pull request against `moe-cache`.
