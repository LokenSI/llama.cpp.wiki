# LokenSI/llama.cpp

Fork of [GenerelSchwerz/llama.cpp](https://github.com/GenerelSchwerz/llama.cpp), whose
`moe-cache` branch keeps a MoE model's hot experts on a 16 GB GPU and streams the rest.

This fork adds a fix for running that on **Windows via WSL2**, where pinned host memory is
capped below RAM and the upstream fallback silently moves every expert onto the CPU.

## Pages

- **[Notable Runs — Windows/WSL2](Notable-Runs-—-Windows-WSL2)** — the measured run: 47.6 tok/s
  cold, 52.6–53.2 warm, on an RTX 5070 Ti that is also driving the display.

## Branches

| Branch | What it is |
|---|---|
| [`moe-cache-pinned-budget`](https://github.com/LokenSI/llama.cpp/tree/moe-cache-pinned-budget) | Upstream `b46f7f7a4` plus the pinned-memory fix. One commit, one file. Offered upstream as a PR. |
| [`moe-cache-wsl2`](https://github.com/LokenSI/llama.cpp/tree/moe-cache-wsl2/wsl2) | That, plus `wsl2/` — the Docker rig, the scripts, 173 raw result logs, and the full setup guide. |

**Start here:** [`wsl2/README.md`](https://github.com/LokenSI/llama.cpp/tree/moe-cache-wsl2/wsl2)
