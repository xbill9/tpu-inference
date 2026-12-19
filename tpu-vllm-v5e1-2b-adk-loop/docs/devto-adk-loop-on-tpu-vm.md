---
title: "A Four-Agent ADK Loop on One Cloud TPU VM, With Gemma 4 and a Public Web Port"
published: false
description: "Four ADK agents, a web app and Gemma 4 E2B on vLLM all run on one Cloud TPU v5e-1 VM. One command starts them. Six course topics produced six courses, at a median of 52.4 seconds each."
tags: gemma, adk, tpu, vllm
cover_image: https://raw.githubusercontent.com/xbill9/tpu-inference/main/tpu-vllm-v5e1-2b-adk-loop/docs/devto-loop-cover.ae4a94ba.jpg
---

A Cloud TPU VM can hold a whole multi-agent application: the model on the TPU, and the agents and web app on the host CPU beside it. This one runs four ADK agents that talk over A2A: a researcher, a judge, a content builder and an orchestrator. Give the web app a topic and it returns a short course. Every model call goes to Gemma 4 E2B on vLLM at `127.0.0.1:8000`, on the same machine.

One `make up` starts all of it, and the web app answers on the VM's public port 8080. Six topics produced six courses, at a median of 52.4 seconds each.

This article provides a step by step guide to running an ADK researcher and judge loop on a Cloud TPU v5e-1 VM next to Gemma 4 E2B served by vLLM, then opening its web port for testing.

https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk-loop

It follows [The ADK Hello World on a Cloud TPU VM, Next to Gemma 4](https://dev.to/gde/the-adk-hello-world-on-a-cloud-tpu-vm-next-to-gemma-4-5b9b), which runs a single agent on the same kind of machine.

---

#### The Findings

**Six topics, six courses.** For every topic the researcher searched Wikipedia, the judge passed the research in the first round, and the course came back with a title and 4 to 6 sections.

**A course takes 52.4 s at the median, from 48.6 to 57.8 s.** The same agents on a laptop, calling the same model over the internet, took 54.2 s (48.3 to 65.1 s), and a second set of six on a TPU VM took 56.4 s (52.5 to 61.1 s). The ranges overlap, so running the agents beside the model made no measurable difference to the speed of a course.

**The judge's JSON holds up on a 2B-class model.** The judge must answer with a `status` and a `feedback` field. ADK sends that schema to vLLM, and every verdict parsed.

**The loop repeats when the judge says no.** With the first verdict forced to `fail`, all six topics still produced a course, in two or three rounds and 89.9 s at the median.

**What to do with it.**

- 🟢 Put the whole application on the TPU VM when you want one thing to start, one address to test and one thing to delete.
- 🟢 Run the agents in a container with `--net=host`. They get a current Python and reach vLLM at `127.0.0.1:8000`.
- ⚠️ The public port has no login and no TLS. Use it for a test, and narrow the firewall rule to your own address if the test runs for long.
- ⚠️ The application goes away with the TPU. Flex-start capacity ends at its run limit.

---

#### At This Point You Should Have…

- A Google Cloud project with Cloud TPU v5e quota in us-west4-a and the `gcloud` CLI
- A Hugging Face token in Secret Manager as `hf-token`, readable by the TPU VM's service account
- A clone of [xbill9/tpu-inference](https://github.com/xbill9/tpu-inference), directory `tpu-vllm-v5e1-2b-adk-loop`

The agents run on the VM. The laptop needs `gcloud`, `make` and the rig's Python packages (`make install`), which `make up` uses to write the startup script.

---

#### What Is Running Where?

Everything below is on one VM:

| Process | Port | Open to the internet |
| :--- | ---: | :--- |
| Web app | 8080 | yes |
| vLLM, Gemma 4 E2B on the TPU | 8000 | yes, in this project |
| Researcher | 8001 | no |
| Judge | 8002 | no |
| Content builder | 8003 | no |
| Orchestrator | 8004 | no |

The agents listen on `127.0.0.1` only. The model calls stay on the machine; the researcher's Wikipedia search goes out to the internet.

---

#### Step 1 — The Loop

The orchestrator is two ADK workflow agents, one inside the other. The inner one repeats research and judging up to three times, and the outer one then hands over to the content builder:

```python
research_loop = LoopAgent(
    name="research_loop",
    description="Iteratively researches and judges until quality standards are met.",
    sub_agents=[researcher, judge, escalation_checker],
    max_iterations=3,
)

root_agent = SequentialAgent(
    name="course_creation_pipeline",
    description="A pipeline that researches a topic and then builds a course from it.",
    sub_agents=[research_loop, content_builder],
)
```

`researcher`, `judge` and `content_builder` are `RemoteA2aAgent` objects, each pointing at the agent card of a separate process. `escalation_checker` reads the judge's verdict and ends the loop when the status is `pass`.

---

#### Step 2 — A Judge That Answers in JSON

The judge has no tools. Its answer is a Pydantic model:

```python
class JudgeFeedback(BaseModel):
    """Structured feedback from the Judge agent."""
    status: Literal["pass", "fail"] = Field(
        description="Whether the research is sufficient ('pass') or needs more work ('fail')."
    )
    feedback: str = Field(
        description="Detailed feedback on what is missing or needs clarification if status is 'fail'. If 'pass', a brief confirmation."
    )
```

ADK passes it as `output_schema`, LiteLLM sends it to vLLM as a `json_schema` response format, and the loop's decision becomes a string comparison in code.

---

#### Step 3 — Pointing Four Agents at One vLLM

All the agents that call a model share one function. LiteLLM's OpenAI client does the work, and the address comes from the environment:

```python
def gemma_model() -> LiteLlm:
    return RetryEmptyLiteLlm(
        model="openai/" + os.environ.get("GEMMA_MODEL", "google/gemma-4-E2B-it"),
        api_base=os.environ.get("GEMMA_API", "http://127.0.0.1:8000/v1"),
        api_key="local",  # vLLM here checks no key; LiteLLM needs one set
        **sampling(),
    )
```

`RetryEmptyLiteLlm` asks again when a turn comes back with no text and no tool call. `sampling()` sends Gemma 4's own settings with every request: temperature 1.0, top-k 64, top-p 0.95.

---

#### Step 4 — Starting the Agents at Boot

The TPU's startup script starts vLLM in Docker and waits until it is ready. `make up` adds `loop_boot.sh` to the end of it. That part downloads the directory from GitHub, builds the agents' container and starts it:

```bash
sudo docker build -q -t adk-loop -f Dockerfile.agent .
sudo docker run -d --name adk-loop --restart unless-stopped --net=host \
  -e GEMMA_MODEL="$VLLM_MODEL" -e GEMMA_API=http://127.0.0.1:8000/v1 \
  -e APP_HOST=0.0.0.0 -e APP_PORT="$LOOP_PORT" \
  -v "$LOOP_DIR:/app" adk-loop ./run_local.sh
```

The container is `python:3.13-slim`, because the TPU image ships Python 3.10.12 and google-adk needs 3.11 or later. `APP_HOST=0.0.0.0` applies to the web app alone.

---

#### Step 5 — Opening the Web Port

Two things open port 8080: a firewall rule for a network tag, and that tag on the TPU VM. `make up` runs `make firewall` first, which creates the rule if the project does not have it:

```plaintext
$ make firewall
allow-vllm-8080	0.0.0.0/0	tcp:8080	vllm-server
```

The queued resource is then created with `--tags=vllm-server`.

---

#### 🔎 Tip: Limit Who Can Reach It

`0.0.0.0/0` is everyone. When the rule does not exist yet, `WEB_SOURCE` sets the address range it is created with:

```bash
make up WEB_SOURCE=203.0.113.7/32
```

An existing rule keeps its range, so change that one with `gcloud compute firewall-rules update`. `make tunnel` needs no open port at all: it puts the web app on `localhost:8000` over SSH.

---

#### Step 6 — One Command

```bash
make up               # flex-start v5e-1, 2-hour limit: vLLM, then the agents, all on the VM
make wait             # until vLLM, then the web app, answer on the external IP
make url              # http://<tpu-ip>:8080/
```

From the request to a web page that answers took 20 minutes 52 seconds. The TPU VM itself arrived in 45 seconds; nearly all of the rest is vLLM downloading, loading and compiling the model. The agents and web app were up a little over a minute after vLLM:

```plaintext
# queued resource created 2026-12-19T13:35:41Z (08:35:41 EST)
08:55:25 vLLM up: http://136.85.156.192:8000/v1
08:56:40 web app up: http://136.85.156.192:8080/
```

The listening ports on the VM match the table above:

```plaintext
0.0.0.0:8080    python3   web app
0.0.0.0:8000    vllm
127.0.0.1:8001  python3   researcher
127.0.0.1:8002  python3   judge
127.0.0.1:8003  python3   content builder
127.0.0.1:8004  python3   orchestrator
```

---

#### Step 7 — A Course Through the Public Port

A request from the laptop to the TPU's public address, on the endpoint the web page uses:

```bash
curl -sN -X POST http://<tpu-ip>:8080/api/chat_stream -H 'content-type: application/json' \
  -d '{"message":"Create a short course about the Apollo 11 moon landing."}'
```

It streams one JSON line per stage, then the course. This one finished in about a minute:

```plaintext
http 200  total 61.609076 s
```

In the browser, over `make tunnel`, the page shows each stage as it runs (Researching, Fact-Checking, Writing). The topic "how bees make honey" came back as a course with eight modules and a table of contents.

---

#### Step 8 — Six Topics, Scored by Code

`make smoke` sends six topics through the web app on the VM. Code then reads the orchestrator's ADK session and checks each one: whether the researcher called its search tool, what the judge decided, how many rounds ran, and whether the course has a title and sections.

```plaintext
topic                                 seconds  rounds  judge  sections
the history of the Erie Canal            57.7       1  pass          6
how vaccines train the immune system     48.6       1  pass          6
the basics of photosynthesis             54.1       1  pass          5
the French Revolution                    48.6       1  pass          4
how TCP congestion control works         57.8       1  pass          5
the life cycle of stars                  50.7       1  pass          5
6 of 6 topics: course with H1 and H2, researcher searched Wikipedia
```

The check covers structure. Whether each course is factually right was not scored.

---

#### Step 9 — When the Judge Says No

In all of those runs the judge passed the first round, so the repeat path needs its own test. `JUDGE_FAIL_FIRST=1` replaces the first verdict with a fixed `fail` and a request for dates, names and figures. Six topics, with the agents on the laptop and the model on the TPU:

- 🟢 All six produced a course.
- 🟢 Three took two rounds. On the other three the real judge also failed the second round, so they took three.
- ⚠️ One topic still had a `fail` after the third round. The builder wrote the course anyway, because the loop ends at three.
- ⚠️ The content builder's prompt doubled, from a median of 1,571 tokens to 3,134. ADK's `RemoteA2aAgent` forwards the whole session, so the builder receives every research draft and every verdict.

---

#### Compare and Contrast

The same agent code and package versions, the same model and the same six topics:

| Where the agents run | Courses | Median s per course | Range |
| :--- | ---: | ---: | ---: |
| TPU VM, started by `make up` | 6/6 | 52.4 | 48.6–57.8 |
| Laptop, over the internet | 6/6 | 54.2 | 48.3–65.1 |
| TPU VM, agents copied over by hand | 6/6 | 56.4 | 52.5–61.1 |

- **TPU VM.** 🟢 One command, one address, nothing running on the laptop. 🟢 Other people can open it. ⚠️ Gone when the TPU is.
- **Laptop.** 🟢 Edit and rerun with no copy step. ⚠️ The application stops when the laptop does.

---

#### So, Which One?

For writing the agents, the laptop. For showing them to someone or testing the whole application, the TPU VM: the speed is the same, and everything is behind one URL.

---

#### Summary

The goal of this article was to run a four-agent ADK research and judge loop entirely on a Cloud TPU VM, next to Gemma 4 E2B on vLLM, with its web app open for testing. The key to the solution was a startup script that waits for vLLM and then starts the agents in a container on the host network. The results were:

- 🟢 Six of six topics produced a course, at a median of 52.4 s.
- 🟢 Every judge verdict was valid JSON.
- 🟢 The web app answers on the VM's public port 8080, with no manual step after `make up`.
- 🟢 With a forced first `fail`, the loop repeated and still produced six of six courses.
- ⚠️ The agents ran no faster beside the model than from a laptop.
- ⚠️ The public port has no login and no TLS.

Scope: one Cloud TPU v5e-1 in us-west4-a (AMD EPYC 7B13 host), vLLM `0.35.0rc1.dev639+gb54e0cc44`, google-adk 2.17.1, a2a-sdk 1.4.1, LiteLLM 1.114.1 (1.114.2 for the boot timing and the Apollo 11 request), google-genai 3.12.0, Python 3.13.18 in the container, on 2026-12-18 and 2026-12-19. The laptop is an i7-1360P with Python 3.14.7. The laptop runs and the copied-over VM runs used one TPU; the `make up` runs used another of the same type. Gemma 4 E2B (`google/gemma-4-E2B-it`), one course at a time, one run per topic in each set. The forced-`fail` runs had the agents on the laptop only.

The strategy for running a multi-agent ADK loop on a Cloud TPU VM next to Gemma 4 was validated with an incremental step by step approach.

---

#### References

- [tpu-vllm-v5e1-2b-adk-loop on GitHub](https://github.com/xbill9/tpu-inference/tree/main/tpu-vllm-v5e1-2b-adk-loop)
- [The ADK Hello World on a Cloud TPU VM, Next to Gemma 4](https://dev.to/gde/the-adk-hello-world-on-a-cloud-tpu-vm-next-to-gemma-4-5b9b)
- [Updating Google's Multi-Agent Codelab for ADK 2.0 and A2A 1.x](https://dev.to/gde/updating-googles-multi-agent-codelab-for-adk-20-and-a2a-1x-4cpg)
- [multi-agent-loop-gemma4-local on GitHub](https://github.com/xbill9/multi-agent-loop-gemma4-local)
- [Agent Development Kit](https://google.github.io/adk-docs/)
- [vLLM TPU](https://github.com/vllm-project/tpu-inference)
- [Cloud TPU queued resources](https://docs.cloud.google.com/tpu/docs/queued-resources)
- [Gemma 4 E2B on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it)

Hope you enjoyed it!
