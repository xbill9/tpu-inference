
# ---- Appended by `make up`: the ADK researcher/judge loop on this VM, beside vLLM. ----
# Runs once vLLM reports startup complete. Fetches this rig from GitHub at LOOP_REF, builds the
# agents' container (the TPU image's Python 3.10 is below google-adk's 3.11) and starts the four
# agents and the web app with --restart unless-stopped. The web app listens on 0.0.0.0:LOOP_PORT;
# the TPU carries the network tag that opens that port (make firewall).
LOOP_REPO="__LOOP_REPO__"
LOOP_REF="__LOOP_REF__"
LOOP_RIG="__LOOP_RIG__"
LOOP_PORT="__LOOP_PORT__"
LOOP_DIR=/opt/loop
echo "Fetching $LOOP_RIG from $LOOP_REPO at $LOOP_REF..."
rm -rf "$LOOP_DIR" && mkdir -p "$LOOP_DIR/results" "$LOOP_DIR/logs"
for i in $(seq 1 5); do
  curl -sfL "https://codeload.github.com/$LOOP_REPO/tar.gz/$LOOP_REF" -o /tmp/loop.tgz && break
  sleep 10
done
top=$(tar tzf /tmp/loop.tgz | head -1 | cut -d/ -f1)
tar xzf /tmp/loop.tgz -C "$LOOP_DIR" --strip-components=2 --exclude="$top/$LOOP_RIG/results" "$top/$LOOP_RIG"
rm -f /tmp/loop.tgz
cd "$LOOP_DIR"
sed -n '/^a2a-sdk/,/^uvicorn/p' requirements.txt > requirements-agent.txt
sudo docker build -q -t adk-loop -f Dockerfile.agent .
sudo docker rm -f adk-loop > /dev/null 2>&1 || true
sudo docker run -d --name adk-loop --restart unless-stopped --net=host \
  -e GEMMA_MODEL="$VLLM_MODEL" -e GEMMA_API=http://127.0.0.1:8000/v1 \
  -e APP_HOST=0.0.0.0 -e APP_PORT="$LOOP_PORT" \
  -v "$LOOP_DIR:/app" adk-loop ./run_local.sh
{ date -u +%FT%TZ; echo "source $LOOP_REPO@$LOOP_REF"
  sudo docker run --rm adk-loop sh -c 'python --version; pip show google-adk a2a-sdk litellm google-genai | grep -E "^(Name|Version)"'
  lscpu | grep "Model name"; curl -s 127.0.0.1:8000/version; echo; } > "$LOOP_DIR/results/host-vm.txt"
for i in $(seq 1 180); do
  curl -sf "127.0.0.1:$LOOP_PORT/" > /dev/null && echo "ADK loop web app up on :$LOOP_PORT" && exit 0
  sleep 2
done
echo "ERROR: the ADK loop web app did not answer on :$LOOP_PORT"
sudo docker logs adk-loop
exit 1
