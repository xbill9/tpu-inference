---
title: "The ADK Hello World on a Cloud TPU VM, Next to Gemma 4"
published: false
description: "The ADK 2.x hello world agent runs on the host CPU of a Cloud TPU v5e-1 and calls Gemma 4 E2B on vLLM at 127.0.0.1. Scored by code over 200 sessions, it answers right 200 times in 200, at 1.27 seconds per question."
tags: gemma, adk, tpu, vllm
cover_image: https://raw.githubusercontent.com/xbill9/tpu-inference/main/tpu-vllm-v5e1-2b-adk/docs/devto-vm-cover.246a4c04.jpg
---

A Cloud TPU VM is a full Linux host with a TPU attached, and its CPU can run the agent as well as serve the model. The ADK 2.x hello world agent runs in a container on the host CPU of a TPU v5e-1 and calls Gemma 4 E2B on vLLM at `127.0.0.1:8000`. Scored by code over 200 sessions, it answers right 200 times in 200, at 1.27 seconds per question at the median.

The agent is the weather and time agent from the ADK quickstart, with two additions: a retry for empty turns and a tool that computes the hours between two cities. The same code runs from a laptop against the same TPU; that run, on the same night, is the comparison at the end.

This article provides a step by step guide to running the ADK 2.x hello world on a Cloud TPU v5e-1 VM next to Gemma 4 E2B served by vLLM, then scoring it with a 10-case eval over 200 ADK sessions.

https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk

---

#### The Findings

**The agent answers right 200 times in 200.** Every tool call named the right city, every reply repeated the time the tool returned, and no reply invented weather.

**Every time difference came from the tool.** All 20 runs of the difference question stated 17 hours, the right answer.

**A question takes 1.27 s at the median, 0.16 s less than the same agent on a laptop.** The laptop run against the same vLLM took 1.43 s. The gap is 0.15 to 0.18 s on every one-turn question and 0.32 s on the two-turn one, which is one laptop-to-TPU round trip (0.081 s on an open connection) for each model call. On the VM that trip takes 0.0006 s.

**The VM's own Python is too old for ADK.** The TPU image ships Python 3.10.12, and google-adk 2.16 requires 3.11 or later. A `python:3.13-slim` container on the host network runs the agent and still reaches vLLM at `127.0.0.1`.

**What to do with it.**

- 🟢 Run the agent on the TPU VM when its users are not on your laptop: nothing crosses the internet but the user's question and the answer.
- 🟢 Run ADK in a container with `--net=host`. It gets a current Python and keeps `127.0.0.1:8000`.
- ⚠️ The agent goes away with the TPU. Flex-start capacity ends at its run limit, and `make down` deletes both.
- ⚠️ Reach the web UI through an SSH tunnel: it listens only on the VM's own `127.0.0.1`.

---

#### At This Point You Should Have…

- A Google Cloud project with Cloud TPU v5e quota in us-west4-a and the `gcloud` CLI
- A Hugging Face token in Secret Manager as `hf-token`, readable by the TPU VM's service account
- A clone of [xbill9/tpu-inference](https://github.com/xbill9/tpu-inference), directory `tpu-vllm-v5e1-2b-adk`

Nothing else is installed on the laptop: `gcloud` copies the agent to the VM and opens the tunnel.

---

#### Step 1 — The Machine

One Cloud TPU v5e chip (`v5litepod-1`) in us-west4-a. The host has an AMD EPYC 7B13 with 24 vCPUs and 47 GB of memory. `make vm-push` records the versions the agent runs with:

```plaintext
$ cat results/host-vm.txt
Python 3.13.18
Name: google-adk
Version: 2.16.1
Name: litellm
Version: 1.113.4
Model name:                         AMD EPYC 7B13
{"version":"0.35.0rc1.dev639+gb54e0cc44"}
```

---

#### Step 2 — The TPU

`make up` creates a flex-start queued resource with a 2-hour limit. Its startup script pulls `vllm/vllm-tpu:nightly`, reads the Hugging Face token from Secret Manager and starts vLLM in Docker on the host network, with tool calling on:

```bash
vllm serve google/gemma-4-E2B-it --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --generation-config vllm
```

`make wait` polls until `/v1/models` answers. From the request to a serving model took 19 minutes 9 seconds, flex-start's wait for capacity included:

```plaintext
# make up issued 2026-12-14T01:27:46Z (20:27:46 EST)
20:46:55 vLLM up: http://34.186.26.36:8000/v1
```

---

#### Step 3 — A Container for ADK

The TPU image's Python is 3.10.12. google-adk 2.16 declares `Requires-Python >=3.11`, so the agent gets its own Python in a container. The agent code is mounted at run time, so a change needs no rebuild:

```dockerfile
# The ADK agent on the TPU VM, beside vLLM. --net=host puts vLLM at 127.0.0.1:8000.
FROM python:3.13-slim
RUN pip install --no-cache-dir google-adk litellm
WORKDIR /app
```

Every run uses `--net=host`, so `127.0.0.1:8000` inside the container is vLLM on the VM:

```make
VM_ENV = -e GEMMA_MODEL=$(MODEL_NAME) -e GEMMA_API=http://127.0.0.1:8000/v1
VM_DOCKER = sudo docker run --rm --net=host $(VM_ENV) -v $$HOME/adk:/app adk-agent
```

`make vm-push` copies `agents/`, `eval/` and `adk_cli.py` to `~/adk` on the VM with `gcloud compute tpus tpu-vm scp` and builds the image there.

---

#### Step 4 — Pointing ADK at 127.0.0.1

The agent's model is LiteLLM's OpenAI client, and the address comes from the environment. The code is the same file the laptop runs:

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

vLLM starts with `--generation-config vllm`, so `sampling()` sends Gemma 4's own settings with every request: temperature 1.0, top-k 64, top-p 0.95.

---

#### Step 5 — The Agent in the ADK CLI, on the VM

Three questions piped into `adk run` in the container, over SSH:

```plaintext
$ date
Mon Dec 14 01:48:23 UTC 2026
[weather_time_agent]: The current time in Tokyo is 10:48:29 AM on December 14, 2026 (JST+0900).
[weather_time_agent]: I am sorry, but I cannot provide you with the current weather in Paris as I do not have access to a live weather data provider.
[weather_time_agent]: Tokyo is 17 hours ahead of Los Angeles.
```

The VM's clock read 01:48 UTC, so 10:48 in Tokyo is right, and so is 17 hours.

---

#### Step 6 — The ADK Web UI, Through a Tunnel

`make vm-web` starts `adk web` on the VM bound to `127.0.0.1:8766` and forwards that port to the laptop over the same SSH connection:

```make
vm-web:
	$(SSH) -- -L $(WEB_PORT):127.0.0.1:$(WEB_PORT) '$(VM_DOCKER) python adk_cli.py web --host 127.0.0.1 --port $(WEB_PORT) agents'
```

One question typed into it in Chrome at `localhost:8766`, with the events the page listed:

```plaintext
#1 What time is it in Seoul, and how many hours ahead of London is it?
#2 get_current_time("Seoul")  get_time_difference
#4 The current time in Seoul is 11:00:49 AM on December 14, 2026 (KST+0900). Seoul is 9 hours ahead of London.
```

Both tools were called in one turn, and 9 hours is right for December. The VM's log shows the request: `"POST /run_sse HTTP/1.1" 200 OK`.

---

#### Step 7 — The Eval, on the VM

`eval/run_eval.py` runs ten questions as ADK sessions through ADK's `Runner`, 20 times each. Every session is scored by code from the events ADK records: which tools were called and for which city, whether the reply repeats the time the tool returned, gives no weather, invents no time for an unknown city, and states the right hour difference. `make vm-eval` runs it in the container and copies the results back:

```bash
make vm-eval     # 200 sessions into results/e2b-on-tpu.jsonl
make summary
```

```plaintext
== e2b-on-tpu: 200 of 200 passed, median 1.27 s per case
   city 20/20  alias 20/20  iana 20/20  weather 20/20  both 20/20  no-tool 20/20  unknown 20/20  follow-up 20/20  two-cities 20/20  difference 20/20
   failures: 
   hour differences stated: {'17': 20} (expected 17)
   weather answered without calling the tool: 0, of which no weather given: 0
```

---

#### 🔎 Tip: Time the Round Trip on an Open Connection

A request on a fresh connection pays for the TCP handshake as well as the request, so it measures about two round trips. A request on a connection already open measures one, and so does ping. From the laptop to the TPU:

```plaintext
laptop median round trip (new connection each time):  0.164 s
laptop median round trip, connection open:            0.081 s
ping -c 5: rtt min/avg/max/mdev = 76.722/80.927/88.594/4.220 ms
VM container -> 127.0.0.1:8000:                       0.0006 s
```

The open-connection figure is the one that matches the eval: a one-turn tool question makes two model calls, and two times 0.081 s is the 0.16 s gap between the laptop and the VM. That LiteLLM reuses its connection between calls is inferred from this match, not traced.

---

#### Compare and Contrast

The same agent code, the same eval and the same sampling, against the same vLLM on the same TPU, run one after the other on 2026-12-14:

| Where the agent runs | Passed | Median s per case | Round trip to vLLM |
| :--- | ---: | ---: | ---: |
| 🥇 TPU VM host CPU, container | 200/200 | 1.27 | 0.0006 s |
| Laptop CPU, over the internet | 199/200 | 1.43 | 0.081 s |

| Case | Laptop s | TPU VM s | Gap s |
| :--- | ---: | ---: | ---: |
| city | 1.35 | 1.19 | 0.16 |
| alias | 1.28 | 1.12 | 0.16 |
| iana | 1.43 | 1.27 | 0.16 |
| weather | 1.13 | 0.97 | 0.16 |
| both | 2.12 | 1.95 | 0.18 |
| no-tool | 1.87 | 1.69 | 0.18 |
| unknown | 0.89 | 0.74 | 0.15 |
| follow-up (two turns) | 2.70 | 2.38 | 0.32 |
| two-cities | 1.94 | 1.76 | 0.18 |
| difference | 1.09 | 0.93 | 0.16 |

- **TPU VM.** 🟢 0.16 s less per question. 🟢 Nothing to install on the laptop; the agent can serve users who are not on it. ⚠️ Needs a container for a current Python. ⚠️ Gone when the TPU is.
- **Laptop.** 🟢 Edit and rerun with no copy step. 🟢 The agent outlives the TPU and can point at another one. ⚠️ Every model call pays the round trip.

199 against 200 is no difference at this sample size (Fisher's exact test, p = 1.00): the laptop's one failure was an empty final reply after a correct tool call.

---

#### So, Which One?

For development, the laptop: the code is where you edit it and 0.16 s a question does not matter at the keyboard. For an agent that other people or programs call, the TPU VM: the model is 0.0006 s away, and the only traffic that leaves the machine is the question and the answer.

---

#### Summary

The goal of this article was to run the ADK 2.x hello world agent on the host CPU of a Cloud TPU VM, next to Gemma 4 E2B on vLLM, and measure how often it answers right and how fast. The key to the solution was a Python 3.13 container on the host network, which gives ADK the Python it needs and keeps vLLM at `127.0.0.1:8000`. The results were:

- 🟢 200 of 200 sessions right.
- 🟢 Every stated time difference was right, from the tool.
- 🟢 1.27 s per question at the median, 0.16 s less than the same agent on a laptop.
- 🟢 The CLI and the ADK web UI both run on the VM; the web UI reaches the laptop through an SSH tunnel.
- ⚠️ The TPU image's Python 3.10.12 is older than the 3.11 that ADK requires.

Scope: one Cloud TPU v5e-1 in us-west4-a (AMD EPYC 7B13 host, 24 vCPUs), vLLM `0.35.0rc1.dev639+gb54e0cc44`, ADK 2.16.1, LiteLLM 1.113.4, Python 3.13.18 in the container, on 2026-12-14. The laptop run used an i7-1360P with Python 3.14.7, the same ADK and LiteLLM, against the same vLLM. Gemma 4 E2B bf16 (`google/gemma-4-E2B-it`), one request at a time, thinking off, temperature 1.0, top-k 64, top-p 0.95. Ten cases, 20 sampled sessions each; the 20 sessions of a case share its question, so the 200 are not fully independent. Weather is never live in this agent, by design.

The strategy for running the ADK hello world on a Cloud TPU VM next to Gemma 4 was validated with an incremental step by step approach.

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
