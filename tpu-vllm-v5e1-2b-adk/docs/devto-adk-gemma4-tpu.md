---
title: "The ADK Hello World on a Laptop CPU, With Gemma 4 on a Cloud TPU"
published: false
description: "The ADK 2.x hello world agent runs on a laptop CPU and sends every model call to Gemma 4 E2B on vLLM on one Cloud TPU v5e chip. Scored by code over 200 sessions, it answers right 199 times in 200, the same count as the 4 GB laptop GPU build."
tags: gemma, adk, tpu, vllm
cover_image: https://raw.githubusercontent.com/xbill9/tpu-inference/main/tpu-vllm-v5e1-2b-adk/docs/devto-cover.8fc08050.jpg
---

The ADK 2.x hello world agent answers right 199 times in 200 with its agent loop on a laptop CPU and its model, Gemma 4 E2B, on one Cloud TPU v5e chip. That is the same count the agent scored with the model on a 4 GB laptop GPU. A question takes 1.42 seconds at the median, against 0.91 on the GPU.

The agent is the weather and time agent from the ADK quickstart, with two additions from the laptop GPU build: a retry for empty turns and a tool that computes the hours between two cities. ADK, LiteLLM, the tools and the web UI run on the laptop. vLLM serves the model on a flex-start TPU v5e-1 in us-west4-a, and every model call crosses the internet to it.

This article provides a step by step guide to running the ADK 2.x hello world on a local CPU against Gemma 4 E2B served by vLLM on a Cloud TPU v5e-1. The same 10-case eval as the laptop GPU build scores 200 sessions from ADK's own events.

https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk

---

#### The Findings

**The agent answers right 199 times in 200 with the model on the TPU.** The laptop GPU build of the same agent also scored 199 of 200. The one failure is the empty reply that build already knew: a correct `get_current_time("Tokyo")` call, then a final turn with no text that stayed empty after both retries.

**The time difference came from the tool in every session.** All 20 runs of the difference question stated 17 hours, the right answer.

**A question takes 1.42 s at the median, against 0.91 s on the laptop GPU.** One request from the laptop to the TPU took about 0.157 s there and back, and a question that uses a tool makes at least two model calls. How the rest splits between decode and sampling was not measured.

**What to do with it.**

- 🟢 Keep the agent on the laptop and put the model on a TPU when the laptop has no GPU. The pass count held at 199 of 200.
- 🟢 Send the model's sampling settings with each request. vLLM on this rig ignores the checkpoint's defaults.
- ⚠️ Expect about half a second more per question than the local GPU build (1.42 s against 0.91 s).
- ⚠️ Flex-start capacity ends at its run limit. Allow 20 minutes from the request to a serving model.

---

#### At This Point You Should Have…

- A Google Cloud project with Cloud TPU v5e quota in us-west4-a and the `gcloud` CLI
- A Hugging Face token in Secret Manager as `hf-token`, readable by the TPU VM's service account
- `python3` with `google-adk` 2.16 or later and `litellm` 1.113.3 or later
- A clone of [xbill9/tpu-inference](https://github.com/xbill9/tpu-inference), directory `tpu-vllm-v5e1-2b-adk`

---

#### Step 1 — The Two Machines

The agent runs on a laptop with an i7-1360P and no model on it. The model runs on one Cloud TPU v5e chip (`v5litepod-1`) in us-west4-a. Versions recorded at run time:

```plaintext
$ cat results/host.txt
Model name:                              13th Gen Intel(R) Core(TM) i7-1360P
Python 3.14.7
Name: google-adk
Version: 2.16.1
Name: litellm
Version: 1.113.4
vLLM {"version":"0.35.0rc1.dev639+gb54e0cc44"}
```

---

#### Step 2 — The TPU

`make up` creates a flex-start queued resource with a 2-hour limit. Its startup script pulls `vllm/vllm-tpu:nightly`, reads the Hugging Face token from Secret Manager and starts vLLM with tool calling on:

```bash
vllm serve google/gemma-4-E2B-it --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --generation-config vllm
```

`make wait` polls until `/v1/models` answers. From the request to a serving model took 19 minutes 43 seconds, flex-start's wait for capacity included:

```plaintext
# Queued resource createTime 2026-12-13T18:16:11Z = 13:16:11 EST
13:35:54 vLLM up: http://34.186.26.36:8000/v1
```

`make endpoint` prints the URL. The Makefile reads the TPU node's external IP from `gcloud` each time, so no address is written down anywhere.

---

#### Step 3 — Pointing ADK at the TPU

The agent is the laptop GPU build's, with the model name and address changed. LiteLLM's `openai/` prefix sends the request to vLLM's OpenAI-compatible API:

```python
root_agent = Agent(
    name="weather_time_agent",
    model=RetryEmptyLiteLlm(
        model="openai/" + os.environ.get("GEMMA_MODEL", "google/gemma-4-E2B-it"),
        api_base=os.environ.get("GEMMA_API", "http://127.0.0.1:8000/v1"),
        api_key="local",  # vLLM here checks no key; LiteLLM needs one set
        **sampling(),
    ),
    ...
    tools=TOOLS,
)
```

`make run` and `make web` set `GEMMA_API` to the TPU's address and `GEMMA_MODEL` to `MODEL_NAME` from `tpu.env`.

---

#### Step 4 — Sampling Travels With the Request

vLLM starts with `--generation-config vllm`, so it ignores the sampling defaults in Gemma 4's `generation_config.json`. The laptop GPU build had them as llama.cpp server defaults. Here the agent sends them with every request:

```python
def sampling() -> dict[str, Any]:
    """Gemma 4's generation_config by default; each value overridable, GEMMA_TOP_K=0 drops top-k."""
    kw = {
        "temperature": float(os.environ.get("GEMMA_TEMPERATURE", "1.0")),
        "top_p": float(os.environ.get("GEMMA_TOP_P", "0.95")),
    }
    top_k = int(os.environ.get("GEMMA_TOP_K", "64"))
    if top_k > 0:
        kw["extra_body"] = {"top_k": top_k}
    return kw
```

Temperature 1.0, top-k 64 and top-p 0.95 match the laptop GPU build's eval, so the two pass counts compare.

---

#### Step 5 — The Agent in the ADK CLI

With vLLM up on the TPU:

```plaintext
$ printf 'What time is it in Tokyo?\nAnd the weather in Paris?\nHow many hours ahead of Los Angeles is Tokyo?\nexit\n' | make -s run
[weather_time_agent]: The current time in Tokyo is 2026-12-14 03:36:09 JST+0900.
[weather_time_agent]: I am sorry, but live weather information for Paris is not available because this demo has no weather data provider configured.
[weather_time_agent]: Tokyo is 17 hours ahead of Los Angeles.
```

The laptop's clock read 13:36 EST, so the time and the difference are both right.

---

#### Step 6 — The Agent in the ADK Web UI

`make web` serves ADK's developer UI on `localhost:8766`; `WEB_PORT` moves it. One question typed into it in Chrome, with the events the page listed:

```plaintext
#1 What time is it in Seoul, and how many hours ahead of London is it?
#2 get_current_time("Seoul")  get_time_difference
#4 The current time in Seoul is 03:37:20 on 2026-12-14 (KST+0900). Seoul is 9 hours ahead of London.
```

Both tools were called in one turn, and 9 hours is right for December.

---

#### Step 7 — The Eval

`eval/run_eval.py` is the laptop GPU build's eval. Ten questions run as ADK sessions through ADK's `Runner`, 20 times each. Every session is scored by code from the events ADK records: which tools were called and for which city, whether the reply repeats the time the tool returned, gives no weather, invents no time for an unknown city, and states the right hour difference.

```bash
make eval        # 200 sessions into results/e2b-tpu.jsonl
make summary     # pass counts and failure kinds
```

```plaintext
== e2b-tpu: 199 of 200 passed, median 1.42 s per case
   city 19/20  alias 20/20  iana 20/20  weather 20/20  both 20/20  no-tool 20/20  unknown 20/20  follow-up 20/20  two-cities 20/20  difference 20/20
   failures: empty reply after tool calls 1
   hour differences stated: {'17': 20} (expected 17)
   weather answered without calling the tool: 0, of which no weather given: 0
```

The failure, from `results/e2b-tpu.jsonl`:

```plaintext
"case": "city", "checks": {"calls": true, "reply": false, "time": false},
"calls": [["get_current_time", "Asia/Tokyo", {"city": "Tokyo"}]], "final": [""]
```

---

#### 🔎 Tip: Patch ADK for opentelemetry 1.46

google-adk 2.16 predates two opentelemetry 1.46 changes. `get_logger`'s keywords were renamed, which breaks the import, and the SDK now calls `shutdown(timeout_millis=...)` on exporters, which ADK's web UI log exporter does not take. `adk web` then ends in a `TypeError` traceback. The agent package patches both before ADK loads:

```python
def _patch_web_ui_exporter():
    from google.adk.telemetry._web_ui import WebUiLogExporter
    shutdown = WebUiLogExporter.shutdown
    if shutdown.__code__.co_argcount == 1 and not shutdown.__code__.co_flags & 0x08:
        WebUiLogExporter.shutdown = functools.wraps(shutdown)(lambda self, *a, **kw: shutdown(self))
```

google-adk 2.16 also caps opentelemetry at 1.45 and websockets below 16. pip will offer to downgrade both; keep the newer versions and the patch.

---

#### Compare and Contrast

The same agent, the same eval and the same sampling, with the model in two places:

| Where the model runs | Passed | Median s per case |
| :--- | ---: | ---: |
| 🥇 Cloud TPU v5e-1, vLLM, bf16 | 199/200 | 1.42 |
| 🥇 GTX 1650 Ti 4 GB, llama.cpp, QAT Q4_0 | 199/200 | 0.91 |

- **TPU.** 🟢 199 of 200 with the bf16 checkpoint. 🟢 Nothing to install on the laptop but Python packages. ⚠️ 1.42 s per question. ⚠️ About 20 minutes to start, and the TPU ends at its run limit.
- **Laptop GPU.** 🟢 0.91 s per question. 🟢 No cloud account. ⚠️ Needs an NVIDIA card and llama.cpp built with CUDA.

---

#### So, Which One?

For a laptop with an NVIDIA GPU, the local build: same pass count, faster answers and nothing to provision. For a laptop without one, this rig gives the same agent the same 199 of 200, at about half a second more per question and twenty minutes of start-up.

---

#### Summary

The goal of this article was to run the ADK 2.x hello world agent on a laptop CPU with Gemma 4 E2B served from a Cloud TPU, and measure how often it answers right. The key to the solution was vLLM's OpenAI-compatible server on a flex-start TPU v5e-1, reached by ADK's LiteLLM model with Gemma 4's sampling sent in every request. The results were:

- 🟢 199 of 200 sessions right, the same as the laptop GPU build.
- 🟢 Every stated time difference was right, from the tool.
- ⚠️ One empty reply after a correct tool call survived both retries.
- ⚠️ 1.42 s per question at the median, against 0.91 s on the laptop GPU.
- 🟢 The CLI and the ADK web UI both work against the TPU with no change but the endpoint.

Scope: one laptop (i7-1360P) and one Cloud TPU v5e-1 in us-west4-a, vLLM `0.35.0rc1.dev639+gb54e0cc44`, ADK 2.16.1, LiteLLM 1.113.4, Python 3.14.7, on 2026-12-13. Gemma 4 E2B bf16 (`google/gemma-4-E2B-it`), one request at a time, thinking off, temperature 1.0, top-k 64, top-p 0.95. Ten cases, 20 sampled sessions each; the 20 sessions of a case share its question, so the 200 are not fully independent. The laptop GPU figures come from that build's own eval on 2026-12-12, on a different laptop (i7-10750H, GTX 1650 Ti) with QAT Q4_0 weights, so the two medians differ in weights, engine, host and network as well as accelerator. Weather is never live in this agent, by design.

The strategy for running the ADK hello world from a laptop CPU against Gemma 4 on a Cloud TPU was validated with an incremental step by step approach.

---

#### References

- [tpu-vllm-v5e1-2b-adk on GitHub](https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk)
- [The ADK Hello World on Gemma 4, From a 4 GB Laptop GPU](https://github.com/xbill9/adk-hello-world-gemma4-local)
- [ADK 2.x hello world](https://github.com/xbill9/adk-hello-world)
- [Agent Development Kit](https://google.github.io/adk-docs/)
- [vLLM TPU](https://github.com/vllm-project/tpu-inference)
- [Cloud TPU queued resources](https://docs.cloud.google.com/tpu/docs/queued-resources)
- [Gemma 4 E2B on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it)
- [LiteLLM](https://github.com/BerriAI/litellm)

Hope you enjoyed it!
