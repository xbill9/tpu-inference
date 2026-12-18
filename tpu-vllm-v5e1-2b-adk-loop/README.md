# tpu-vllm-v5e1-2b-adk-loop

The ADK researcher/judge loop from [multi-agent-loop-gemma4-local](https://github.com/xbill9/multi-agent-loop-gemma4-local), with every model call served by vLLM on one Cloud TPU v5e chip. Four ADK agents talk over A2A: a researcher, a judge, a content builder and an orchestrator. The orchestrator loops research and judging up to three times, then has the builder write a course. A web app on top takes a topic and shows the course.

The TPU side is the same as the sibling rig `../tpu-vllm-v5e1-2b-adk`: Gemma 4 E2B (`google/gemma-4-E2B-it`), v5litepod-1, flex-start, us-west4-a, project `aisprint-491218`. This rig provisions its own queued resource (`tpu-vllm-v5e1-2b-adk-loop`), so the two can run side by side. The name is the sibling's with a `-loop` suffix: NAMING.md's "Adding a rig" step 3, for a rig that differs only in something no slot captures.

**Everything runs on the TPU VM.** `make up` boots vLLM, then fetches this rig from GitHub, builds the agents' Python 3.13 container and starts the four agents and the web app beside vLLM, against `127.0.0.1:8000`. The web app listens on the VM's port 8080, opened by the firewall rule `allow-vllm-8080` (tcp:8080 from anywhere, to VMs tagged `vllm-server`; `make firewall` creates it if missing). Nothing runs on the laptop.

The same agents can also run on a laptop against the TPU's external IP (`make laptop-run`), for comparison.

Measured 2026-12-18 against vLLM `0.35.0rc1.dev639+gb54e0cc44` on the TPU, with google-adk 2.17.1, a2a-sdk 1.4.1, LiteLLM 1.114.1 and google-genai 3.12.0 on both sides. The laptop is an i7-1360P with Python 3.14.7. The TPU VM is an AMD EPYC 7B13 with Python 3.13.18 in the container (`results/host-*.txt`).

---

#### Findings

**Six course topics, six courses, from both places.** On each topic the researcher called `search_wikipedia`, the judge returned valid JSON with `status: pass`, the loop ended after one round, and the course had an H1 title and 4 to 7 H2 sections. Scored by code from the orchestrator's session (`scripts/smoke.py`).

| Where the agents run | Courses | Rounds | Median seconds per course (range) | Builder prompt tokens, median |
| :--- | ---: | ---: | ---: | ---: |
| This laptop, model on the TPU | 6/6 | 1 each | 54.2 (48.3–65.1) | 1,571 |
| The TPU VM, copied there by hand, model at 127.0.0.1 | 6/6 | 1 each | 56.4 (52.5–61.1) | 1,634.5 |
| The TPU VM, started by `make up` at boot | 6/6 | 1 each | 52.4 (48.6–57.8) | 1,518.5 |

Moving the agents next to vLLM did not shorten a course in these runs. How the time splits between the model calls and the rest was not measured.

**The judge accepts and enforces its JSON schema on vLLM.** Its `output_schema` reaches vLLM as a `json_schema` response format, and every verdict in these runs parsed as `{status, feedback}`.

**The retry path of the loop runs too.** With `JUDGE_FAIL_FIRST=1` the first verdict is a fixed `fail` and the researcher gets its feedback. Six topics from the laptop:

- All 6 produced a course with an H1 and H2 sections.
- 3 took two rounds and 3 took three: the real judge failed a second round on 3 topics.
- One topic still had a `fail` verdict after the third round, and the builder wrote the course anyway, as the orchestrator does after three rounds.
- Median 89.9 s per course (79.8–97.9). The builder's prompt doubled, to a median 3,134 tokens, because ADK's `RemoteA2aAgent` forwards the whole orchestrator session: every research draft and every verdict.
- The orchestrator's session holds one `search_wikipedia` call in 5 of the 6 runs, two in the sixth.

Every row, course text included: `results/loop-laptop.jsonl`, `results/loop-on-tpu-vmpush.jsonl` (copied by hand), `results/loop-on-tpu.jsonl` (started at boot), `results/loop-laptop-failfirst.jsonl`. The boot run's versions are in `results/host-vm.txt`, the same as the others.

**The web port answers from outside.** A `POST /api/chat_stream` to the TPU's external IP on :8080 returned a full Apollo 11 course in 35 s (`logs/` is not committed). The web UI, driven in a browser over `make tunnel`, built a course on "how bees make honey" with eight modules.

---

#### Run it

```bash
make up               # flex-start v5e-1, 2-hour limit (HOURS=4 for longer): vLLM, then the loop, all on the VM
make wait             # until vLLM, then the web app, answer on the external IP (about 20 min after the grant)
make url              # http://<tpu-ip>:8080/ — open it in a browser
make smoke            # six course requests on the VM, scored by code, into results/loop-on-tpu.jsonl
make logs             # boot log tail and the agents' container log
make push             # replace the VM's copy with this working tree (uncommitted changes too) and restart
make down             # delete the queued resource
```

The boot fetches this directory from `xbill9/tpu-inference` at `main` (`LOOP_REF=<sha>` for another commit), so push before `make up`. `make tunnel` puts the web app on `http://localhost:8000` over SSH, for a network that blocks :8080.

On a laptop instead: `make install`, then `make laptop-run`, `make laptop-smoke` in a second terminal, `make laptop-stop`.

`JUDGE_FAIL_FIRST=1` the first verdict is a fixed `fail` and the researcher gets its feedback. Six topics from the laptop:

- All 6 produced a course with an H1 and H2 sections.
- 3 took two rounds and 3 took three: the real judge failed a second round on 3 topics.
- One topic still had a `fail` verdict after the third round, and the builder wrote the course anyway, as the orchestrator does after three rounds.
- Median 89.9 s per course (79.8–97.9). The builder's prompt doubled, to a median 3,134 tokens, because ADK's `RemoteA2aAgent` forwards the whole orchestrator session: every research draft and every verdict.
- The orchestrator's session holds one `search_wikipedia` call in 5 of the 6 runs, two in the sixth.

Every row, course text included: `results/loop-laptop.jsonl`, `results/loop-on-tpu-vmpush.jsonl` (copied by hand), `results/loop-on-tpu.jsonl` (started at boot), `results/loop-laptop-failfirst.jsonl`. The boot run's versions are in `results/host-vm.txt`, the same as the others.

**The web port answers from outside.** A `POST /api/chat_stream` to the TPU's external IP on :8080 returned a full Apollo 11 course in 35 s (`logs/` is not committed). The web UI, driven in a browser over `make tunnel`, built a course on "how bees make honey" with eight modules.

---

#### Run it

```bash
make install          # MCP server + agent packages into the system python3, no venv
make up               # flex-start v5e-1, 2-hour limit (HOURS=4 for longer); vLLM starts on boot
make wait             # until vLLM answers; about 17 min after the TPU is granted
make run              # researcher :8001, judge :8002, builder :8003, orchestrator :8004, web app http://localhost:8000
make smoke            # second terminal: six course requests, scored by code, into results/loop-laptop.jsonl
make stop             # stop the five local services
make down             # delete the queued resource
```

The same agents on the TPU VM:

```bash
make vm-push          # copy the agents to the VM and build their container there
make vm-run           # start them; the web app takes the VM's :8080, because vLLM holds :8000
make vm-smoke         # the six requests on the VM, into results/loop-on-tpu.jsonl
make vm-web           # tunnel the VM's web app to http://localhost:8000
make vm-stop
```

`JUDGE_FAIL_FIRST=1 make laptop-run` forces the first verdict to fail. `BUILDER_CONTEXT=final` or `final_feedback` changes what the builder is sent; see `agents/orchestrator/agent.py`.

---

#### What changed from multi-agent-loop-gemma4-local

- **`shared/gemma.py`** points at vLLM: model `google/gemma-4-E2B-it`, API `GEMMA_API` (the Makefile sets the TPU's external IP; on the VM it is `127.0.0.1:8000/v1`). vLLM here starts with `--generation-config vllm`, so every request carries Gemma 4's sampling: temperature 1.0, top-p 0.95, top-k 64 (`GEMMA_TEMPERATURE`, `GEMMA_TOP_P`, `GEMMA_TOP_K`; `GEMMA_TOP_K=0` sends none). The empty-turn retry is unchanged.
- **`run_local.sh`** checks vLLM's `/health`, moves the web app with `APP_PORT` and binds it to `APP_HOST` (0.0.0.0 on the VM). `scripts/smoke.py` reads the same variable.
- **`loop_boot.sh`** is appended to the vLLM startup script by `make up`. **`Dockerfile.agent`** is the VM's container. `make push` sends the code as a tarball, because `scp` copies the agents' symlinks to `shared/` as plain files, and `adk_app.py` then cannot import `otel_compat`.
- Agents, web app and tests are otherwise the local build's. The researcher searches Wikipedia, because `google_search` is a Gemini built-in tool, and `search_first` makes it search on every new request.
- **`server.py`, `mcp-run.sh`, `chat_ui.py`, `startup_script_template.sh`** are the sibling rig's MCP server, chat page and vLLM startup script.

---

#### License

Apache 2.0. The agents and web app come from [GoogleCloudPlatform/devrel-demos](https://github.com/GoogleCloudPlatform/devrel-demos) (`agents/build-with-ai/production-ready-ai/`) by way of multi-agent-loop.
