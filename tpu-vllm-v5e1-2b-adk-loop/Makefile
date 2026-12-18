# Gemma 4 E2B on vLLM on one Cloud TPU v5e chip (flex-start), driven by the ADK researcher/judge loop
# (researcher, judge, content builder, orchestrator over A2A, and the web app). `make up` boots it all on
# the TPU VM: vLLM, then the loop beside it against 127.0.0.1:8000, with the web app open on :$(VM_APP_PORT).
# The laptop-* targets run the same agents on this machine against the TPU's external IP instead.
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
# What the VM fetches at boot: this rig directory from GitHub at LOOP_REF (push to it first), or `make push`.
LOOP_REPO ?= xbill9/tpu-inference
LOOP_REF ?= main
# The network tag a firewall rule opens tcp:$(VM_APP_PORT) to; `make firewall` creates the rule if missing.
WEB_TAG ?= vllm-server
WEB_RULE ?= allow-vllm-$(VM_APP_PORT)
WEB_SOURCE ?= 0.0.0.0/0

.PHONY: help install firewall up status endpoint url wait logs smoke push restart stop-vm tunnel down \
  laptop-run laptop-smoke laptop-stop chat lint test check

help:
	@echo "make install        pip install requirements.txt into the system python3"
	@echo "make firewall       make sure tcp:$(VM_APP_PORT) is open to VMs tagged $(WEB_TAG) (rule $(WEB_RULE))"
	@echo "make up [HOURS=2]   flex-start v5e-1: boots vLLM, then the ADK loop beside it, web app on :$(VM_APP_PORT)"
	@echo "make status         queued resource state"
	@echo "make wait           poll until vLLM, then the web app, answer on the TPU's external IP"
	@echo "make url            the web app's URL"
	@echo "make logs           the VM's boot log tail and the agents' container log"
	@echo "make smoke          six course requests on the VM, scored by code, into results/loop-on-tpu.jsonl"
	@echo "make push           replace the VM's copy of the agents with this working tree and restart them"
	@echo "make restart        restart the loop's container on the VM; make stop-vm stops it"
	@echo "make tunnel         optional: the VM's web app on http://localhost:$(WEB_PORT) over SSH"
	@echo "make down           delete the queued resource"
	@echo "make laptop-run     the agents on this machine against the TPU's vLLM; laptop-smoke [OUT=x], laptop-stop"
	@echo "make chat           the plain vLLM chat page on http://localhost:8765"
	@echo "make lint | test | check"

install:
	python3 -m pip install -r requirements.txt

firewall:
	@gcloud compute firewall-rules describe $(WEB_RULE) --project=$(GOOGLE_CLOUD_PROJECT) \
	  --format='value(name,sourceRanges.list(),allowed[].map().firewall_rule().list(),targetTags.list())' 2>/dev/null \
	  || gcloud compute firewall-rules create $(WEB_RULE) --project=$(GOOGLE_CLOUD_PROJECT) --network=default \
	       --allow=tcp:$(VM_APP_PORT) --target-tags=$(WEB_TAG) --source-ranges=$(WEB_SOURCE)

up: firewall
	python3 -c "import asyncio, server as s; open('/tmp/$(RIG)-startup.sh','w').write(asyncio.run(s._get_formatted_startup_script(s.MODEL_NAME, zone=s.ZONE)))"
	sed -e 's|__LOOP_REPO__|$(LOOP_REPO)|' -e 's|__LOOP_REF__|$(LOOP_REF)|' -e 's|__LOOP_RIG__|$(RIG)|' \
	  -e 's|__LOOP_PORT__|$(VM_APP_PORT)|' loop_boot.sh >> /tmp/$(RIG)-startup.sh
	bash -n /tmp/$(RIG)-startup.sh
	gcloud alpha compute tpus queued-resources create $(RESOURCE_ID) $(GC) \
	  --runtime-version=v2-alpha-tpuv5-lite --node-id=$(NODE) --accelerator-type=$(ACCELERATOR_TYPE) \
	  --metadata-from-file=startup-script=/tmp/$(RIG)-startup.sh --tags=$(WEB_TAG) \
	  --provisioning-model=flex-start --max-run-duration=$(HOURS)h --valid-until-duration=$(HOURS)h \
	  --labels=purpose=flex-start

status:
	gcloud alpha compute tpus queued-resources describe $(RESOURCE_ID) $(GC) --format='value(state.state)'

endpoint:
	@test -n "$(IP)" || { echo "no node $(NODE) yet; make status"; exit 1; }
	@echo $(API)

url:
	@test -n "$(IP)" || { echo "no node $(NODE) yet; make status"; exit 1; }
	@echo http://$(IP):$(VM_APP_PORT)/

wait:
	@until [ -n "$$(gcloud compute tpus tpu-vm describe $(NODE) $(GC) --format='value(networkEndpoints[0].accessConfig.externalIp)' 2>/dev/null)" ]; do echo "$$(date +%T) waiting for the TPU node"; sleep 30; done
	@ip=$$(gcloud compute tpus tpu-vm describe $(NODE) $(GC) --format='value(networkEndpoints[0].accessConfig.externalIp)'); \
	  until curl -sf -m 5 http://$$ip:8000/v1/models >/dev/null; do echo "$$(date +%T) vLLM not up at $$ip yet"; sleep 30; done; \
	  echo "$$(date +%T) vLLM up: http://$$ip:8000/v1"; \
	  until curl -sf -m 5 http://$$ip:$(VM_APP_PORT)/ >/dev/null; do echo "$$(date +%T) ADK loop not up on :$(VM_APP_PORT) yet"; sleep 15; done; \
	  echo "$$(date +%T) web app up: http://$$ip:$(VM_APP_PORT)/"

# On the TPU VM: the loop's container, beside vLLM, model at 127.0.0.1:8000.
SSH = gcloud compute tpus tpu-vm ssh $(NODE) $(GC)
LOOP_DIR = /opt/loop
VM_RUN = sudo docker run -d --name adk-loop --restart unless-stopped --net=host -e GEMMA_MODEL=$(MODEL_NAME) \
  -e GEMMA_API=http://127.0.0.1:8000/v1 -e APP_HOST=0.0.0.0 -e APP_PORT=$(VM_APP_PORT) -v $(LOOP_DIR):/app adk-loop ./run_local.sh
VM_WAIT = for i in $$(seq 120); do curl -sf localhost:$(VM_APP_PORT)/ >/dev/null && echo "web app up on :$(VM_APP_PORT)" && exit 0; sleep 1; done; sudo docker logs adk-loop; exit 1

logs:
	$(SSH) --command='sudo tail -n 25 /var/log/vllm-startup.log; echo ----; sudo docker logs --tail 25 adk-loop 2>&1'

smoke:
	mkdir -p results logs
	$(SSH) --command='sudo docker exec -e APP_PORT=$(VM_APP_PORT) -e SMOKE_OUT=results/loop-on-tpu.jsonl adk-loop python scripts/smoke.py $(TOPICS)' | tee logs/smoke-loop-on-tpu.out
	gcloud compute tpus tpu-vm scp $(NODE):$(LOOP_DIR)/results/loop-on-tpu.jsonl $(NODE):$(LOOP_DIR)/results/host-vm.txt results/ $(GC)

# A tarball, because scp copies the agents' symlinks to shared/ as plain files and adk_app.py then misses otel_compat.
push:
	sed -n '/^a2a-sdk/,/^uvicorn/p' requirements.txt > requirements-agent.txt
	tar czf /tmp/$(RIG)-loop.tgz --exclude=__pycache__ agents shared app scripts run_local.sh requirements.txt requirements-agent.txt Dockerfile.agent
	rm requirements-agent.txt
	gcloud compute tpus tpu-vm scp /tmp/$(RIG)-loop.tgz $(NODE):/tmp/loop.tgz $(GC) --scp-flag=-q
	$(SSH) --command='sudo docker rm -f adk-loop >/dev/null 2>&1; sudo mkdir -p $(LOOP_DIR)/results $(LOOP_DIR)/logs \
	  && sudo tar xzf /tmp/loop.tgz -C $(LOOP_DIR) --recursive-unlink && cd $(LOOP_DIR) \
	  && sudo docker build -q -t adk-loop -f Dockerfile.agent . && $(VM_RUN) && $(VM_WAIT)'

restart:
	$(SSH) --command='sudo docker restart adk-loop && $(VM_WAIT)'

stop-vm:
	$(SSH) --command='sudo docker rm -f adk-loop'

tunnel:
	$(SSH) -- -N -L $(WEB_PORT):127.0.0.1:$(VM_APP_PORT)

down:
	gcloud alpha compute tpus queued-resources delete $(RESOURCE_ID) $(GC) --force --quiet

# The same agents on this machine, against the TPU's vLLM over its external IP.
laptop-run:
	@test -n "$(IP)" || { echo "no node $(NODE) yet; make up, then make wait"; exit 1; }
	$(AGENT_ENV) ./run_local.sh

laptop-smoke:
	mkdir -p results
	{ date -u +%FT%TZ; python3 --version; python3 -m pip show google-adk a2a-sdk litellm google-genai | grep -E '^(Name|Version)'; \
	  lscpu | grep 'Model name'; curl -s http://$(IP):8000/version; echo; } | tee results/host-$(OUT).txt
	SMOKE_OUT=results/$(OUT).jsonl python3 scripts/smoke.py $(TOPICS)

laptop-stop:
	-fuser -k 8000/tcp 8001/tcp 8002/tcp 8003/tcp 8004/tcp

chat:
	python3 chat_ui.py --upstream http://$(IP):8000

lint:
	ruff check shared agents app scripts tests
	bash -n run_local.sh loop_boot.sh

test:
	python3 -m compileall -q shared agents app scripts tests
	python3 -m unittest discover -s tests -v

check: lint test
