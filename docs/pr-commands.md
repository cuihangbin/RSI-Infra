# Pull request commands

Post one exact command as a **new comment** on an open PR. Leading and trailing whitespace, including blank lines, is ignored. Extra text and multiple commands in one comment are rejected. Edits and inline reviews do not trigger commands. The workflow must be on the default branch. For CPU commands, the bot posts a receipt and updates the same comment with the attempt result, Python job outcomes and elapsed time. If the run is still pending after ten minutes, follow the attempt link in the comment. For private GPU requests, check **Actions → PR commands → Summary**.

| Comment | Who can request | Effect |
|---|---|---|
| `/ci run` | Writer or eligible author | Rerun all jobs of the completed PR CI run |
| `/ci retry` | Writer or eligible author | Retry failed jobs and their dependents |
| `/ci cancel` | Writer | Cancel active PR CPU CI only |
| `/benchmark run` | Writer or author | Request a same-settings base vs head comparison |
| `/profile run` | Writer or author | Request two separate runs of a reviewed local CUDA workload under Nsight Systems and Nsight Compute |
| `/rsi run` | Writer or author | Request tuning on the staged head followed by comparison to the staged base |

An eligible author has a PR labeled `ready` or a GitHub review decision of `APPROVED`. CPU CI still starts automatically on pushes and PRs. Commands target only an existing pull-request run of `ci.yml` for the current head. They cannot start a missing first run or approve a fork.

## One approval per private job

The comment workflow runs on GitHub-hosted infrastructure. It never checks out the PR, opens SSH, registers a self-hosted runner or receives lab credentials. Green on a GPU request means the **request** workflow finished. No GPU result is implied.

1. The owner reviews both revisions and prepares the private plan below. Keep keys, host names, prompts, endpoints and reports out of GitHub.
2. On a trusted workstation, use a reviewed checkout of the default branch, GitHub CLI authenticated as the owner of `cuihangbin/RSI-Infra`, and a private SSH alias in `RSI_GPU_HOST`. Verify the host key independently. Only the owner should have access to this SSH account.
3. Check the request and copy the command from the Actions summary. Its form is `python3 -I scripts/approve_gpu.py PR COMMENT BASE_SHA HEAD_SHA ACTION`. Always inspect the arguments and the private plan. The launcher checks the live PR and original comment, requires a typed confirmation in a terminal, and checks GitHub again before connecting. No unattended approval option exists.
4. The worker accepts one job at a time. Each started job consumes its comment ID, even on failure. Use a new comment and approval for another attempt. Reports stay in `~/.rsi-gpu/runs/COMMENT/`. Review them privately before sharing any findings. There is no automatic posting or deployment.

## Private worker setup

Provision only with separate authorization, under an owner-controlled account on a dedicated test host. Install a reviewed copy into a private virtual environment at `~/.rsi-gpu/venv` with Python 3.9+ and the package installed there. The launcher runs that environment's Python with `-I -m rsi_infra.approved`. No daemon is needed. Never grant PR authors write access to the worker, environment or inputs.

Create a private directory `~/.rsi-gpu/plans/PR/BASE_SHA/HEAD_SHA/` using full commit hashes. The operator is responsible for matching these revisions to separately reviewed builds. The worker does not build PR code, validate the identity of running servers or start inference servers.

For benchmarking and tuning, supply these files in the plan directory.

- `spec.json` follows [the pool example](../examples/vllm-pool.json). Set actual TP, request count, allowed knobs, seeds, SLOs and budget. Use disjoint holdout content when possible.
- `gpus` contains physical indexes to monitor, e.g. `0,1`. This selects telemetry only. Limit device access in the workloads themselves.
- `base` and `head` are trusted executable [runner adapters](runners.md) for their respective builds. Each reads one JSON task on stdin and returns one measurement on stdout within 600 seconds. Use identical models, prompts, expected answers, load and warmup. With the pool runner, set a separate absolute `RSI_POOL_MANIFEST` in each wrapper and exec the reviewed runner. Use real quality checks. Never hardcode a passing result.

The benchmark runs base, head, head, base per holdout seed. RSI additionally searches the head's approved configurations with the existing specialists and verifies a finalist against the untuned head. The final comparison includes the selected configuration, so its gain can include both code and tuning changes. Use the benchmark to isolate code changes. Both orders must pass quality, failures, latency and goodput gates. GPU telemetry suggests follow-up investigations and does not determine the verdict. Results include `request.json`, `report.json` and `report.md`.

For profiling only, provide an executable `workload` that launches **local GPU kernels** and is safe to repeat. A client calling an existing HTTP server will not capture the server's kernels. The worker runs the program twice, with a 600-second limit per profiling command. It needs `nsys`, `ncu` and permission to read GPU counters. It saves a timeline, kernel time summary and NCU percentage metrics for up to five launches. Missing prerequisites fail the job. The worker never changes driver settings.
