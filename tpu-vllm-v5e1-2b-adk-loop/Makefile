# Gemma 4 E2B on vLLM on one Cloud TPU v5e chip (flex-start), driven by the ADK researcher/judge loop
# (researcher, judge, content builder, orchestrator over A2A, and the web app). The agents run either
# on this machine against the TPU's external IP, or on the TPU VM itself against 127.0.0.1:8000.
-include tpu.env
RIG := $(notdir $(CURDIR))
RESOURCE_ID ?= $(RIG)
NODE := $(RESOURCE_ID)-node
HOURS ?= 2
GC := --zone=$(GOOGLE_CLOUD_ZONE) --project=$(GOOGLE_CLOUD_PROJECT)
IP = $(shell gcloud compute tpus tpu-vm describe $(NODE) $(GC) --format='value(networkEndpoints[0].accessConfig.externalIp)' 2>/dev/null)
API = http://$(IP):8000/v1
AGENT_ENV = GEMMA_MODEL=$(MODEL_NAME) GEMMA_API=$(API)
VM_APP_PORT ?= 8080
WEB_PORT ?= 8000
TOPICS = "the history of the Erie Canal" "how vaccines train the immune system" \
  "the basics of photosynthesis" "the French Revolution" "how TCP congestion control works" \
  "the life cycle of stars"
OUT ?= loop-laptop

.PHONY: help install up status endpoint wait run smoke chat stop down vm-push vm-run vm-smoke vm-web vm-stop lint test check

help:
	@echo "make install        pip install requirements.txt into the system python3 (MCP server + agents)"
	@echo "make up [HOURS=2]   create the flex-start v5e-1 queued resource; vLLM starts on boot"
	@echo "make status         queued resource state"
	@echo "make endpoint       the vLLM URL on the TPU VM"
	@echo "make wait           poll until vLLM answers /v1/models (about 17 min after the TPU is granted)"
	@echo "make run            the four agents and the web app on this machine (http://localhost:8000), model on the TPU"
	@echo "make smoke [OUT=x]  with make run going: six course requests, scored by code, into results/\$$OUT.jsonl"
	@echo "make stop           stop the five local services"
	@echo "make chat           the plain vLLM chat page on http://localhost:8765"
	@echo "make vm-push        copy the agents to the TPU VM and build their container there"
	@echo "make vm-run         start the agents and the web app on the TPU VM (web app on its :$(VM_APP_PORT))"
	@echo "make vm-smoke       the six course requests on the VM, into results/loop-on-tpu.jsonl"
	@echo "make vm-web         tunnel the VM's web app to http://localhost:$(WEB_PORT)"
	@echo "make vm-stop        stop the agents on the VM"
	@echo "make down           delete the queued resource"
	@echo "make lint | test | check"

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
	@test -n "$(IP)" || { echo "no node $(NODE) yet; make up, then make wait"; exit 1; }
	$(AGENT_ENV) ./run_local.sh

smoke:
	mkdir -p results
	{ date -u +%FT%TZ; python3 --version; python3 -m pip show google-adk a2a-sdk litellm google-genai | grep -E '^(Name|Version)'; \
	  lscpu | grep 'Model name'; curl -s http://$(IP):8000/version; echo; } | tee results/host-$(OUT).txt
	SMOKE_OUT=results/$(OUT).jsonl python3 scripts/smoke.py $(TOPICS)

stop:
	-fuser -k 8000/tcp 8001/tcp 8002/tcp 8003/tcp 8004/tcp

chat:
	python3 chat_ui.py --upstream http://$(IP):8000

# The same agents on the TPU VM itself: model at 127.0.0.1:8000 instead of across the internet.
SSH = gcloud compute tpus tpu-vm ssh $(NODE) $(GC)
VM_ENV = -e GEMMA_MODEL=$(MODEL_NAME) -e GEMMA_API=http://127.0.0.1:8000/v1 -e APP_PORT=$(VM_APP_PORT)
VM_DOCKER = sudo docker run --net=host $(VM_ENV) -v $$HOME/loop:/app

vm-push:
	mkdir -p results
	sed -n '/^a2a-sdk/,/^uvicorn/p' requirements.txt > /tmp/$(RIG)-requirements-agent.txt
	$(SSH) --command='rm -rf ~/loop && mkdir -p ~/loop/results ~/loop/logs'
	cp /tmp/$(RIG)-requirements-agent.txt requirements-agent.txt
	# A tarball, because scp copies the agents' symlinks to shared/ as files and adk_app.py then misses otel_compat.
	tar czf /tmp/$(RIG)-loop.tgz --exclude=__pycache__ agents shared app scripts run_local.sh Dockerfile.agent requirements-agent.txt
	rm requirements-agent.txt
	gcloud compute tpus tpu-vm scp /tmp/$(RIG)-loop.tgz $(NODE):loop/ $(GC) --scp-flag=-q
	$(SSH) --command='date -u +%FT%TZ; cd ~/loop && tar xzf $(RIG)-loop.tgz && rm $(RIG)-loop.tgz && sudo docker build -q -t adk-loop -f Dockerfile.agent . \
	  && sudo docker run --rm adk-loop sh -c "python --version; pip show google-adk a2a-sdk litellm google-genai | grep -E \"^(Name|Version)\"" \
	  && lscpu | grep "Model name" && curl -s 127.0.0.1:8000/version' | tee results/host-vm.txt

vm-run:
	-$(SSH) --command='sudo docker rm -f adk-loop >/dev/null 2>&1'
	$(SSH) --command='$(VM_DOCKER) -d --name adk-loop adk-loop ./run_local.sh && for i in $$(seq 120); do curl -sf localhost:$(VM_APP_PORT)/ >/dev/null && echo "web app up on the VM :$(VM_APP_PORT)" && exit 0; sleep 1; done; sudo docker logs adk-loop; exit 1'

vm-smoke:
	mkdir -p logs
	$(SSH) --command='sudo docker exec -e APP_PORT=$(VM_APP_PORT) -e SMOKE_OUT=results/loop-on-tpu.jsonl adk-loop python scripts/smoke.py $(TOPICS)' | tee logs/smoke-loop-on-tpu.out
	gcloud compute tpus tpu-vm scp $(NODE):loop/results/loop-on-tpu.jsonl results/ $(GC)

vm-web:
	$(SSH) -- -N -L $(WEB_PORT):127.0.0.1:$(VM_APP_PORT)

vm-stop:
	$(SSH) --command='sudo docker rm -f adk-loop'

down:
	gcloud alpha compute tpus queued-resources delete $(RESOURCE_ID) $(GC) --force --quiet

lint:
	ruff check shared agents app scripts tests
	bash -n run_local.sh

test:
	python3 -m compileall -q shared agents app scripts tests
	python3 -m unittest discover -s tests -v

check: lint test
