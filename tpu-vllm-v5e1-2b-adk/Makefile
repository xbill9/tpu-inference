# Gemma 4 E2B on vLLM on one Cloud TPU v5e chip (flex-start), driven by the ADK hello world agent on the local CPU.
-include tpu.env
RIG := $(notdir $(CURDIR))
RESOURCE_ID ?= $(RIG)
NODE := $(RESOURCE_ID)-node
HOURS ?= 2
GC := --zone=$(GOOGLE_CLOUD_ZONE) --project=$(GOOGLE_CLOUD_PROJECT)
IP = $(shell gcloud compute tpus tpu-vm describe $(NODE) $(GC) --format='value(networkEndpoints[0].accessConfig.externalIp)' 2>/dev/null)
API = http://$(IP):8000/v1
AGENT_ENV = GEMMA_MODEL=$(MODEL_NAME) GEMMA_API=$(API)
OUT ?= e2b-tpu
WEB_PORT ?= 8766

.PHONY: help install up status endpoint wait run web chat eval summary down lint test vm-push vm-run vm-web vm-eval

help:
	@echo "make install        pip install requirements.txt into the system python3 (MCP server + ADK agent)"
	@echo "make up [HOURS=2]   create the flex-start v5e-1 queued resource; vLLM starts on boot"
	@echo "make status         queued resource state"
	@echo "make endpoint       the vLLM URL on the TPU VM"
	@echo "make wait           poll until vLLM answers /v1/models (about 17 min after the TPU is granted)"
	@echo "make run            chat with the ADK agent in the terminal (agent on this CPU, model on the TPU)"
	@echo "make web            ADK web UI on http://localhost:$(WEB_PORT)"
	@echo "make chat           the plain vLLM chat page on http://localhost:8765"
	@echo "make eval [OUT=x]   the 10-case hello-world eval, 20 runs each, into results/\$$OUT.jsonl"
	@echo "make summary        pass counts and failure kinds for results/*.jsonl"
	@echo "make vm-push        copy the agent to the TPU VM and build its container there"
	@echo "make vm-run         the agent in the terminal, on the TPU VM against vLLM at 127.0.0.1:8000"
	@echo "make vm-web         ADK web UI on the TPU VM, tunnelled to http://localhost:$(WEB_PORT)"
	@echo "make vm-eval        the eval on the TPU VM, into results/e2b-on-tpu.jsonl"
	@echo "make down           delete the queued resource"
	@echo "make lint | test"

install:
	python3 -m pip install -r requirements.txt

up:
	python3 -c "import asyncio, server as s; open('/tmp/$(RIG)-startup.sh','w').write(asyncio.run(s._get_formatted_startup_script(s.MODEL_NAME, zone=s.ZONE)))"
	gcloud alpha compute tpus queued-resources create $(RESOURCE_ID) $(GC) \
	  --runtime-version=v2-alpha-tpuv5-lite --node-id=$(NODE) --accelerator-type=$(ACCELERATOR_TYPE) \
	  --metadata-from-file=startup-script=/tmp/$(RIG)-startup.sh \
	  --provisioning-model=flex-start --max-run-duration=$(HOURS)h --valid-until-duration=$(HOURS)h \
	  --labels=purpose=flex-start

status:
	gcloud alpha compute tpus queued-resources describe $(RESOURCE_ID) $(GC) --format='value(state.state)'

endpoint:
	@test -n "$(IP)" || { echo "no node $(NODE) yet; make status"; exit 1; }
	@echo $(API)

wait:
	@until [ -n "$$(gcloud compute tpus tpu-vm describe $(NODE) $(GC) --format='value(networkEndpoints[0].accessConfig.externalIp)' 2>/dev/null)" ]; do echo "$$(date +%T) waiting for the TPU node"; sleep 30; done
	@ip=$$(gcloud compute tpus tpu-vm describe $(NODE) $(GC) --format='value(networkEndpoints[0].accessConfig.externalIp)'); \
	  until curl -sf -m 5 http://$$ip:8000/v1/models >/dev/null; do echo "$$(date +%T) vLLM not up at $$ip yet"; sleep 30; done; \
	  echo "$$(date +%T) vLLM up: http://$$ip:8000/v1"

run:
	$(AGENT_ENV) python3 adk_cli.py run agents/hello_gemma

web:
	$(AGENT_ENV) python3 adk_cli.py web --port $(WEB_PORT) agents

chat:
	python3 chat_ui.py --upstream http://$(IP):8000

eval:
	mkdir -p results logs
	$(AGENT_ENV) python3 eval/run_eval.py results/$(OUT).jsonl 20 | tee logs/eval-$(OUT).out

summary:
	python3 eval/summary.py

# The agent on the TPU VM itself: same code, model at 127.0.0.1:8000 instead of across the internet.
SSH = gcloud compute tpus tpu-vm ssh $(NODE) $(GC)
VM_ENV = -e GEMMA_MODEL=$(MODEL_NAME) -e GEMMA_API=http://127.0.0.1:8000/v1
VM_DOCKER = sudo docker run --rm --net=host $(VM_ENV) -v $$HOME/adk:/app adk-agent

vm-push:
	$(SSH) --command='rm -rf ~/adk && mkdir -p ~/adk/results'
	gcloud compute tpus tpu-vm scp --recurse agents eval adk_cli.py Dockerfile.agent $(NODE): $(GC) --scp-flag=-q
	$(SSH) --command='mv agents eval adk_cli.py Dockerfile.agent ~/adk/ && sudo docker build -q -t adk-agent -f ~/adk/Dockerfile.agent ~/adk \
	  && sudo docker run --rm adk-agent sh -c "python --version; pip show google-adk litellm | grep -E \"^(Name|Version)\"" \
	  && lscpu | grep "Model name" && curl -s 127.0.0.1:8000/version' | tee results/host-vm.txt

vm-run:
	$(SSH) -- -t '$(VM_DOCKER:--rm=--rm -it) python adk_cli.py run agents/hello_gemma'

vm-web:
	$(SSH) -- -L $(WEB_PORT):127.0.0.1:$(WEB_PORT) '$(VM_DOCKER) python adk_cli.py web --host 127.0.0.1 --port $(WEB_PORT) agents'

vm-eval:
	mkdir -p logs
	$(SSH) --command='$(VM_DOCKER) python eval/run_eval.py results/e2b-on-tpu.jsonl 20' | tee logs/eval-e2b-on-tpu.out
	gcloud compute tpus tpu-vm scp $(NODE):adk/results/e2b-on-tpu.jsonl results/ $(GC)

down:
	gcloud alpha compute tpus queued-resources delete $(RESOURCE_ID) $(GC) --force --quiet

lint:
	ruff check agents eval tests adk_cli.py

test:
	python3 -m unittest discover -s tests -v
