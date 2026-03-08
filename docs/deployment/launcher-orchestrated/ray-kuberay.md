(launcher-orchestrated-ray-kuberay)=

# Ray/KubeRay Execution with Launcher

Use `nemo-evaluator-launcher` with `execution.type=ray` to submit one Ray job per evaluation task against an existing OpenAI-compatible endpoint.

## Quickstart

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

Run:

```bash
nemo-evaluator-launcher run --config path/to/ray_basic.yaml
```

## Optional: Generate KubeRay RayJob Manifests

Switch mode to `rayjob_manifest` for explicit manifest generation:

```yaml
execution:
  submission_mode: rayjob_manifest
  rayjob:
    namespace: eval
    service_account_name: nel-eval
    image: nvcr.io/nvidia/nemo-evaluator-ray:latest
    name_prefix: nel-ray
    ttl_seconds_after_finished: 86400
```

This mode writes YAML manifests but does not apply them.

## Security Hardening for KubeRay Worker Groups

Because some benchmarks may run model-generated code, isolate and harden worker groups:

1. Use dedicated worker groups only for evaluation workloads.
2. Enforce non-root containers and read-only root filesystems where feasible.
3. Drop unnecessary Linux capabilities and apply seccomp/AppArmor constraints.
4. Use least-privilege ServiceAccounts and RBAC; separate control and evaluation privileges.
5. Restrict network egress with NetworkPolicies to only:
   - model endpoint(s),
   - required artifact storage,
   - required package mirrors (if any).
6. Avoid `hostPath` mounts; prefer scoped PVCs/ephemeral volumes.
7. Keep secrets in Kubernetes Secrets and inject by env var names (no plaintext in configs).
8. Pin images by digest and use signed/trusted registries.
9. Prefer runtime isolation defaults from `containerd` and your cluster hardening baseline for untrusted code paths.

