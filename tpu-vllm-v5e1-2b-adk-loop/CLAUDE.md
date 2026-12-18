# CLAUDE.md

Sister of `../tpu-vllm-v5e1-2b-adk`: the same TPU (Gemma 4 E2B on vLLM, flex-start v5e-1, us-west4-a), driven by the ADK researcher/judge loop from `~/multi-agent-loop-gemma4-local` instead of the hello world agent.

## Commands

`make check` (ruff + offline tests). `make up` / `wait` / `url` / `smoke` / `logs` / `push` / `down`: everything on the TPU VM, web app on its public :8080. `make laptop-run` / `laptop-smoke` / `laptop-stop`: agents on this machine instead. `make help` lists them.

## Gotchas

- `make up` appends `loop_boot.sh` to the vLLM startup script; the VM fetches this rig from GitHub at `LOOP_REF` (main), so push first. It skips `results/`, which is in git, or `make smoke` appends to the old rows.
- `shared/` is the source; agent directories symlink to it. `make push` ships a tarball to keep those symlinks: `scp --recurse` copies them as files, and `adk_app.py` then fails on `import otel_compat`.
- On the VM, vLLM holds :8000, so the web app runs on `VM_APP_PORT` (8080), bound to 0.0.0.0; firewall rule `allow-vllm-8080` opens it to the `vllm-server` tag that `make up` sets. Locally it is on :8000.
- The Claude in Chrome extension refuses `http://<ip>:8080` (`ERR_BLOCKED_BY_CLIENT`); drive the UI over `make tunnel WEB_PORT=<free port>` (8090 is taken on this laptop).
- The VM container installs the latest releases. Keep the laptop on the same versions (raise, never downgrade) before comparing the two; google-adk 2.17 pulls opentelemetry back to 1.45, so reinstall the latest with `--no-deps` (`shared/otel_compat.py` patches the 1.46 rename).
- `make down` when done: flex-start bills until the run duration ends or the resource is deleted.

## Python

No virtualenvs; system `python3` and `pip install`. Keep pins `>=` the installed latest, never downgrade; patch breakages in code.
