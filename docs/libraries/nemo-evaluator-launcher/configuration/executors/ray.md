(executor-ray)=

# Ray Executor

The Ray executor runs NeMo Evaluator tasks on an existing Ray cluster (including KubeRay) by submitting one Ray job per evaluation task.

See common concepts and commands in {ref}`executors-overview`.

This executor is designed for evaluating against an existing OpenAI-compatible endpoint (`deployment: none`). It does not deploy model-serving containers.

## Prerequisites

- A reachable Ray Jobs API endpoint (for example `http://ray-head-svc:8265`)
- A Ray runtime image/environment that has:
  - `nemo-evaluator` and required benchmark dependencies
  - access to your target endpoint network path
  - writable output path for evaluation artifacts

## Configuration Overview

```yaml
defaults:
  - execution: ray/default
  - deployment: none
  - _self_

execution:
  type: ray
  jobs_api_url: http://ray-head-svc:8265
  submission_mode: jobs_api
  output_dir: /workspace/nel-ray-results
  task_num_cpus: 1
  poll_interval_s: 5

target:
  api_endpoint:
    url: https://your-endpoint.example.com/v1/chat/completions
    model_id: your-model
    api_key_name: OPENAI_API_KEY

evaluation:
  tasks:
    - name: ifeval
    - name: gsm8k
```

## Submission Modes

### `jobs_api` (default)

- Launcher submits one Ray job per evaluation task.
- `nel status` maps Ray job states to launcher states:
  - `PENDING` -> `pending`
  - `RUNNING` -> `running`
  - `SUCCEEDED` -> `success`
  - `FAILED` -> `failed`
  - `STOPPED` -> `killed`

### `rayjob_manifest`

- Launcher generates KubeRay `RayJob` manifests only.
- No `kubectl apply` is performed by launcher.
- Jobs remain in pending launcher state until you apply and manage manifests yourself.

## Key Fields

- `execution.jobs_api_url`: Ray Jobs API base URL.
- `execution.submission_mode`: `jobs_api` or `rayjob_manifest`.
- `execution.runtime_env_working_dir`: optional working directory path used for Ray runtime env.
- `execution.task_timeout_s`: optional timeout (seconds) per task wrapper command.
- `execution.rayjob.*`: required fields for manifest mode (`namespace`, `service_account_name`, `image`).

## KubeRay Security Notes

Some benchmarks may execute model-generated code. For KubeRay worker groups used for evaluation jobs:

- Use dedicated worker groups for evaluation workloads (isolation from trusted services).
- Run as non-root with read-only root filesystem where possible.
- Drop unnecessary Linux capabilities and enforce seccomp/AppArmor policies.
- Use least-privilege ServiceAccounts and tight RBAC.
- Apply NetworkPolicies to restrict egress to only required endpoints and stores.
- Avoid `hostPath`; prefer scoped PVCs or ephemeral volumes.
- Store API keys in Kubernetes Secrets and inject via environment variables.
- Pin and sign images; avoid mutable tags in production.

