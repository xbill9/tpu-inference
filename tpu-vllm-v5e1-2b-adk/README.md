# tpu-vllm-v5e1-2b-adk

The [ADK hello world](https://github.com/xbill9/adk-hello-world) agent from `~/adk-hello-world-gemma4-local`, running on the local CPU, with its model served by vLLM on one Cloud TPU v5e chip. The TPU side is the same as `../tpu-vllm-v5e1-2b`: Gemma 4 E2B (`google/gemma-4-E2B-it`), v5litepod-1, flex-start, us-west4-a, project `aisprint-491218`. Only the client differs: ADK reaches vLLM's OpenAI-compatible endpoint through LiteLLM, so the agent loop, the tools and the web UI run on this machine, and every model call goes to the TPU.

The name is the TPU rig's with an `-adk` suffix: NAMING.md's "Adding a rig" step 3 gives a suffix to a rig that differs only in something no slot captures. The suffix is not a fine-tune token. This rig provisions its own queued resource (`tpu-vllm-v5e1-2b-adk`), so it can run beside the sibling rig.

Measured 2026-12-13 on an i7-1360P laptop, against vLLM `0.35.0rc1.dev639+gb54e0cc44` on the TPU: ADK 2.16.1, LiteLLM 1.113.4, Python 3.14.7 (`results/host.txt`).

---

#### Findings

**The agent passes 199 of 200 runs with the model on the TPU**, the same count as the local GPU build (`adk-hello-world-gemma4-local`, 199 of 200 for E2B with both additions). The one failure is the one that build already knows about: an empty reply after a correct `get_current_time("Tokyo")` call, which stayed empty after both retries.

**The time difference came from the tool every time.** All 20 runs of the difference case stated 17 hours, the right answer.

**A case takes a median 1.42 s, against 0.91 s on the local GPU.** A request from this laptop to the TPU in us-west4-a takes about 0.157 s there and back (GET `/v1/models`, 10 tries), and a tool-using case makes at least two model calls. How much of the rest is decode was not measured.

| Where the model runs | Passed | Median seconds per case |
| :--- | ---: | ---: |
| TPU v5e-1, vLLM, bf16 (this rig) | 199/200 | 1.42 |
| GTX 1650 Ti, llama.cpp, QAT Q4_0 ([adk-hello-world-gemma4-local](https://github.com/xbill9/adk-hello-world-gemma4-local)) | 199/200 | 0.91 |

Both use the retry for empty turns and `get_time_difference`, and both sample at Gemma 4's generation_config (temperature 1.0, top-k 64, top-p 0.95). The weights differ: bf16 here, QAT Q4_0 there.

Every case is in `results/e2b-tpu.jsonl` and the run log in `logs/eval-e2b-tpu.out` (not committed).

---

#### Run it

```bash
make install          # MCP server + ADK agent packages into the system python3
make up               # flex-start v5e-1, 2-hour limit (HOURS=4 for longer); vLLM starts on boot
make wait             # until vLLM answers; about 17 min after the TPU is granted
make web              # ADK web UI on http://localhost:8766 (WEB_PORT=... to move it)
make run              # or chat with the agent in the terminal
make chat             # or the plain vLLM chat page on http://localhost:8765
make down             # delete the queued resource
```

The same agent on the TPU VM itself, against vLLM at `127.0.0.1:8000` (a Python 3.13 container: the TPU image's Python 3.10 is below ADK's 3.11):

```bash
make vm-push          # copy the agent to the VM and build its container there
make vm-run           # CLI on the VM
make vm-web           # web UI on the VM, tunnelled to http://localhost:8766
make vm-eval          # the eval on the VM, into results/e2b-on-tpu.jsonl
```

2026-12-14, same vLLM: on the VM 200/200 at a median 1.27 s per case, from this laptop 199/200 at 1.43 s (`docs/evidence/compare-2.txt`).

`make endpoint` prints the vLLM URL. The Makefile looks up the TPU node's external IP each time, so nothing is hardcoded.

```
[user]: What time is it in Tokyo?
[weather_time_agent]: The current time in Tokyo is 2026-12-14 03:36:09 JST+0900.
[user]: And the weather in Paris?
[weather_time_agent]: I am sorry, but live weather information for Paris is not available because this demo has no weather data provider configured.
[user]: How many hours ahead of Los Angeles is Tokyo?
[weather_time_agent]: Tokyo is 17 hours ahead of Los Angeles.
```

---

#### How it works

- **On the TPU:** `startup_script_template.sh` from the sibling rig, unchanged. It runs vLLM in Docker with `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --generation-config vllm`.
- **On this machine:** `agents/hello_gemma/agent.py` is the local-GPU agent with its model pointed at `GEMMA_API` (the TPU's `:8000/v1`) and `GEMMA_MODEL` (`MODEL_NAME` from `tpu.env`).
  - vLLM here ignores the checkpoint's sampling defaults, so the agent sends Gemma 4's with every request: `GEMMA_TEMPERATURE`, `GEMMA_TOP_P`, `GEMMA_TOP_K`, which default to 1.0, 0.95 and 64.
  - On this vLLM build top-k costs about 14 ms per token (see `../tpu-vllm-v5e1-2b/README.md`). `GEMMA_TOP_K=0` leaves it out.
  - `GEMMA_RETRY_EMPTY` and `GEMMA_DIFF_TOOL` work as in the local build.
- **`agents/hello_gemma/otel_compat.py`** patches two opentelemetry 1.46 changes that google-adk 2.16 predates:
  - `get_logger`'s renamed keywords, which break the import.
  - `shutdown(timeout_millis=...)`, which `adk web` hits at exit.
- **`eval/run_eval.py`** is the local build's 10-case eval, unchanged apart from the model name. `make eval` runs it 20 times and `make summary` counts the results. `eval/report.py` is the local build's report, and it reads that build's result files, not this rig's.
- **`server.py`, `mcp-run.sh`, `chat_ui.py`** are the sibling rig's MCP server and chat page. `.mcp.json` at the repo root registers this rig's server as `tpu-vllm-v5e1-2b-adk`.

---

#### Scope

One laptop, one TPU in us-west4-a, one request at a time, thinking off, 10 cases with 20 sampled runs each. The 20 runs of a case share its question, so the 200 runs are not fully independent. The local-GPU figures come from that project's results and were measured on a different laptop. Weather is never live in this agent, by design.
