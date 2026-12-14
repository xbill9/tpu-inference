---
title: "The ADK Hello World on a Laptop CPU, With Gemma 4 on a Cloud TPU"
published: false
description: "The ADK 2.x hello world agent runs on a laptop CPU and sends every model call to Gemma 4 E2B on vLLM on one Cloud TPU v5e chip. Scored by code over 200 sessions, it answers right 199 times in 200, at 1.42 seconds per question."
tags: gemma, adk, tpu, vllm
cover_image: https://raw.githubusercontent.com/xbill9/tpu-inference/main/tpu-vllm-v5e1-2b-adk/docs/devto-cover.8fc08050.jpg
---

The ADK 2.x hello world agent can keep its whole agent loop on a laptop and borrow a Cloud TPU for the model. ADK, LiteLLM, the tools and the web UI run on the laptop CPU. Gemma 4 E2B runs in vLLM on one Cloud TPU v5e chip, and every model call crosses the internet to it. Scored by code over 200 sessions, the agent answers right 199 times in 200, at 1.42 seconds per question at the median.

The agent is the weather and time agent from the ADK quickstart, with two additions: a retry for empty turns and a tool that computes the hours between two cities. The TPU is a flex-start v5e-1 in us-west4-a, created and deleted by `make`.

This article provides a step by step guide to running the ADK 2.x hello world on a local CPU against Gemma 4 E2B served by vLLM on a Cloud TPU v5e-1, then scoring it with a 10-case eval over 200 ADK sessions.

https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk

---

#### The Findings

**The agent answers right 199 times in 200.** The one failure is an empty reply: a correct `get_current_time("Tokyo")` call, then a final turn with no text that stayed empty after both retries.

**Every time difference came from the tool.** All 20 runs of the difference question stated 17 hours, the right answer.

**A question takes 1.42 s at the median, and 0.16 s of it is the trip to the TPU.** A second run the next night, against the same vLLM, timed the same agent on the laptop and on the TPU VM itself: 1.43 s against 1.27 s. A request from the laptop takes 0.081 s there and back on an open connection, and a one-turn tool question makes two model calls.

**What to do with it.**

- 🟢 Keep the agent where you develop and put only the model on the TPU. Nothing but Python packages is installed on the laptop.
- 🟢 Send the model's sampling settings with each request. vLLM on this rig ignores the checkpoint's defaults.
- ⚠️ Every model call pays the round trip to the TPU: 0.081 s here, twice for a one-turn tool question.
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

LiteLLM's `openai/` prefix sends ADK's model calls to vLLM's OpenAI-compatible API. The model name and the address come from the environment:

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

vLLM starts with `--generation-config vllm`, so it ignores the sampling defaults in Gemma 4's `generation_config.json`. The agent sends them with every request instead:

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

Temperature 1.0, top-k 64 and top-p 0.95 are the values in the checkpoint's `generation_config.json`.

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

`eval/run_eval.py` runs ten questions as ADK sessions through ADK's `Runner`, 20 times each. Every session is scored by code from the events ADK records: which tools were called and for which city, whether the reply repeats the time the tool returned, gives no weather, invents no time for an unknown city, and states the right hour difference.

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

The same agent code, the same eval and the same sampling, against the same vLLM on the same TPU, run one after the other on 2026-12-14. The second placement runs ADK in a container on the TPU VM's host CPU and calls vLLM at `127.0.0.1:8000`:

| Where the agent runs | Passed | Median s per case | Round trip to vLLM |
| :--- | ---: | ---: | ---: |
| Laptop CPU, over the internet | 199/200 | 1.43 | 0.081 s |
| 🥇 TPU VM host CPU, container | 200/200 | 1.27 | 0.0006 s |

- **Laptop.** 🟢 Edit and rerun with no copy step. 🟢 The agent outlives the TPU and can point at another one. ⚠️ Every model call pays the round trip: 0.15 to 0.18 s per one-turn question, 0.32 s for the two-turn one.
- **TPU VM.** 🟢 0.16 s less per question. 🟢 The agent can serve users who are not on the laptop. ⚠️ The TPU image's Python 3.10.12 is older than the 3.11 that ADK requires, so the agent runs in a container. ⚠️ Gone when the TPU is.

199 against 200 is no difference at this sample size (Fisher's exact test, p = 1.00).

---

#### So, Which One?

For development, the laptop: the code is where you edit it, and 0.16 s a question does not matter at the keyboard. For an agent that other people or programs call, move it onto the TPU VM next to the model.

---

#### Summary

The goal of this article was to run the ADK 2.x hello world agent on a laptop CPU with Gemma 4 E2B served from a Cloud TPU, and measure how often it answers right. The key to the solution was vLLM's OpenAI-compatible server on a flex-start TPU v5e-1, reached by ADK's LiteLLM model with Gemma 4's sampling sent in every request. The results were:

- 🟢 199 of 200 sessions right.
- 🟢 Every stated time difference was right, from the tool.
- ⚠️ One empty reply after a correct tool call survived both retries.
- ⚠️ 1.42 s per question at the median; 0.16 s of a one-turn question is the trip to the TPU.
- 🟢 The CLI and the ADK web UI both work against the TPU with no change but the endpoint.

Scope: one laptop (i7-1360P) and one Cloud TPU v5e-1 in us-west4-a, vLLM `0.35.0rc1.dev639+gb54e0cc44`, ADK 2.16.1, LiteLLM 1.113.4, Python 3.14.7, on 2026-12-13. Gemma 4 E2B bf16 (`google/gemma-4-E2B-it`), one request at a time, thinking off, temperature 1.0, top-k 64, top-p 0.95. Ten cases, 20 sampled sessions each; the 20 sessions of a case share its question, so the 200 are not fully independent. The comparison runs used the same laptop, the same versions and the same vLLM on 2026-12-14; the VM run used Python 3.13.18 in a container on an AMD EPYC 7B13 host. Weather is never live in this agent, by design.

The strategy for running the ADK hello world from a laptop CPU against Gemma 4 on a Cloud TPU was validated with an incremental step by step approach.

---

#### References

- [tpu-vllm-v5e1-2b-adk on GitHub](https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk)
- [ADK 2.x hello world](https://github.com/xbill9/adk-hello-world)
- [Agent Development Kit](https://google.github.io/adk-docs/)
- [vLLM TPU](https://github.com/vllm-project/tpu-inference)
- [Cloud TPU queued resources](https://docs.cloud.google.com/tpu/docs/queued-resources)
- [Gemma 4 E2B on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it)
- [LiteLLM](https://github.com/BerriAI/litellm)

Hope you enjoyed it!
