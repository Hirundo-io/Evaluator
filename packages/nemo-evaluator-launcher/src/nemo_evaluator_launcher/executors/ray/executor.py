# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Ray executor implementation for nemo-evaluator-launcher.

This executor submits one Ray Job per evaluation task and maps Ray job states
to launcher execution states. It also supports explicit RayJob manifest
generation mode for KubeRay.
"""

from __future__ import annotations

import os
import pathlib
import shlex
import time
from dataclasses import dataclass
from typing import Any, cast

import yaml
from omegaconf import DictConfig, OmegaConf
from ray.job_submission import JobStatus, JobSubmissionClient

from nemo_evaluator_launcher.common.env_vars import (
    build_reexport_commands,
    collect_eval_env_vars,
    generate_secrets_env,
    redact_secrets_env_content,
)
from nemo_evaluator_launcher.common.execdb import (
    ExecutionDB,
    JobData,
    generate_invocation_id,
    generate_job_id,
)
from nemo_evaluator_launcher.common.helpers import (
    check_unlisted_tasks_safeguard,
    get_api_key_name,
    get_eval_factory_command,
    get_timestamp_string,
)
from nemo_evaluator_launcher.common.logging_utils import logger
from nemo_evaluator_launcher.common.mapping import (
    get_task_definition_for_job,
    load_tasks_mapping,
)
from nemo_evaluator_launcher.common.printing_utils import bold, cyan, grey, red
from nemo_evaluator_launcher.executors.base import (
    BaseExecutor,
    ExecutionState,
    ExecutionStatus,
)
from nemo_evaluator_launcher.executors.registry import register_executor


@dataclass
class _RayTaskSpec:
    job_id: str
    task_name: str
    task_dir: pathlib.Path
    run_script_relpath: str
    run_script_abspath: pathlib.Path
    eval_image: str
    status_detail_raw: str = "PENDING"
    submission_error: str | None = None
    ray_submission_id: str | None = None
    ray_job_name: str | None = None


def _normalize_jobs_api_url(jobs_api_url: str) -> str:
    normalized_url = jobs_api_url.rstrip("/")
    for suffix in ("/api/jobs", "/api/v0/jobs", "/api/v1/jobs"):
        if normalized_url.endswith(suffix):
            return normalized_url[: -len(suffix)]
    return normalized_url


def _create_jobs_client(jobs_api_url: str) -> JobSubmissionClient:
    normalized_url = _normalize_jobs_api_url(jobs_api_url)
    return JobSubmissionClient(normalized_url)


def _ray_status_to_string(status: JobStatus | str) -> str:
    if isinstance(status, JobStatus):
        return str(status.value)
    return str(status)


def _cfg_to_job_config(
    cfg: DictConfig | dict[str, Any] | None,
) -> dict[str, Any] | None:
    if cfg is None:
        return None
    config_obj: object = (
        OmegaConf.to_object(cfg) if isinstance(cfg, DictConfig) else cfg
    )
    if isinstance(config_obj, dict):
        return cast(dict[str, Any], config_obj)
    return None


def _build_runtime_env(
    *,
    base_dir: pathlib.Path,
    runtime_env_working_dir: Any,
    max_parallel_tasks: Any | None = None,
) -> dict[str, Any]:
    runtime_env: dict[str, Any] = {
        "working_dir": str(
            pathlib.Path(runtime_env_working_dir).expanduser().resolve()
            if runtime_env_working_dir
            else base_dir
        )
    }
    if max_parallel_tasks is not None:
        runtime_env["env_vars"] = {
            "NEMO_EVALUATOR_RAY_MAX_PARALLEL_TASKS": str(max_parallel_tasks)
        }
    return runtime_env


def _submit_ray_job(
    *,
    client: JobSubmissionClient,
    entrypoint: str,
    runtime_env: dict[str, Any],
    metadata: dict[str, str],
    entrypoint_num_cpus: int,
) -> str:
    return str(
        client.submit_job(
            entrypoint=entrypoint,
            runtime_env=runtime_env,
            metadata=metadata,
            entrypoint_num_cpus=entrypoint_num_cpus,
        )
    )


def _build_rayjob_manifest(
    *,
    ray_job_name: str,
    namespace: str,
    service_account_name: str,
    image: str,
    entrypoint: str,
    ttl_seconds_after_finished: int,
) -> dict[str, Any]:
    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"name": ray_job_name, "namespace": namespace},
        "spec": {
            "entrypoint": entrypoint,
            "shutdownAfterJobFinishes": True,
            "ttlSecondsAfterFinished": ttl_seconds_after_finished,
            "rayClusterSpec": {
                "headGroupSpec": {
                    "rayStartParams": {},
                    "template": {
                        "spec": {
                            "serviceAccountName": service_account_name,
                            "containers": [{"name": "ray-head", "image": image}],
                        }
                    },
                },
                "workerGroupSpecs": [
                    {
                        "groupName": "eval-workers",
                        "replicas": 1,
                        "minReplicas": 1,
                        "maxReplicas": 1,
                        "rayStartParams": {},
                        "template": {
                            "spec": {
                                "serviceAccountName": service_account_name,
                                "containers": [{"name": "ray-worker", "image": image}],
                            }
                        },
                    }
                ],
            },
        },
    }


def _status_with_progress(
    *,
    job_id: str,
    state: ExecutionState,
    output_dir: str,
) -> ExecutionStatus:
    return ExecutionStatus(
        id=job_id,
        state=state,
        progress={"progress": _get_progress(pathlib.Path(output_dir) / "artifacts")},
    )


def _failure_status(job_id: str, output_dir: str) -> ExecutionStatus:
    return _status_with_progress(
        job_id=job_id,
        state=ExecutionState.FAILED,
        output_dir=output_dir,
    )


def _get_job_listing_value(job_info: Any, field_name: str) -> Any:
    if isinstance(job_info, dict):
        return job_info.get(field_name)
    return getattr(job_info, field_name, None)


def _list_job_statuses(client: JobSubmissionClient) -> dict[str, str]:
    return {
        str(job_id): _ray_status_to_string(status).upper()
        for job_info in client.list_jobs()
        if (job_id := _get_job_listing_value(job_info, "job_id")) is not None
        if (status := _get_job_listing_value(job_info, "status")) is not None
    }


@register_executor("ray")
class RayExecutor(BaseExecutor):
    @staticmethod
    def execute_eval(cfg: DictConfig, dry_run: bool = False) -> str:
        """Submit evaluation jobs to a Ray cluster."""
        RayExecutor._validate_config(cfg)

        invocation_id = str(generate_invocation_id())
        invocation_dir = (
            pathlib.Path(cfg.execution.output_dir).expanduser().resolve()
            / f"{get_timestamp_string(include_microseconds=False)}-{invocation_id}"
        )
        invocation_dir.mkdir(parents=True, exist_ok=True)

        tasks_mapping = load_tasks_mapping()
        task_specs: list[_RayTaskSpec] = []
        unlisted_task_names: list[str] = []
        is_potentially_unsafe = False

        for idx, task in enumerate(cfg.evaluation.tasks):
            task_definition = get_task_definition_for_job(
                task_query=task.name,
                base_mapping=tasks_mapping,
                container=task.get("container"),
                endpoint_type=task.get("endpoint_type"),
            )
            if task_definition.get("is_unlisted", False):
                unlisted_task_names.append(task.name)

            eval_image = task.get("container") or task_definition["container"]
            job_id = generate_job_id(invocation_id, idx)

            task_dir = invocation_dir / task.name
            (task_dir / "logs").mkdir(parents=True, exist_ok=True)
            (task_dir / "artifacts").mkdir(parents=True, exist_ok=True)

            api_key_name = get_api_key_name(cfg)
            eval_env_parsed = collect_eval_env_vars(cfg, task, api_key_name)
            eval_reexport_cmd = ""
            secrets_result = None
            if eval_env_parsed:
                secrets_result = generate_secrets_env({task.name: eval_env_parsed})
                eval_reexport_cmd = build_reexport_commands(task.name, secrets_result)
                (task_dir / ".secrets.env").write_text(secrets_result.secrets_content)

            ef_command_struct = get_eval_factory_command(
                cfg=cfg,
                user_task_config=task,
                task_definition=task_definition,
                output_dir=str(task_dir / "artifacts"),
            )
            is_potentially_unsafe = (
                is_potentially_unsafe or ef_command_struct.is_potentially_unsafe
            )
            run_script = _build_run_script(
                task_name=task.name,
                eval_factory_command=ef_command_struct.cmd,
                eval_factory_command_debug=ef_command_struct.debug,
                eval_reexport_cmd=eval_reexport_cmd,
                task_timeout_s=cfg.execution.get("task_timeout_s"),
            )
            run_script_path = task_dir / "run.sh"
            run_script_path.write_text(run_script)

            if dry_run:
                print(
                    cyan(
                        f"\n=========== Task script | {task.name}/run.sh ===========\n"
                    )
                )
                print(grey(run_script))
                if secrets_result:
                    print(
                        cyan(
                            f"\n=========== Secrets (redacted) | {task.name}/.secrets.env ===========\n"
                        )
                    )
                    print(
                        grey(
                            redact_secrets_env_content(
                                secrets_result.secrets_content,
                                secrets_result.literal_disambiguated_names,
                            )
                        )
                    )

            task_specs.append(
                _RayTaskSpec(
                    job_id=job_id,
                    task_name=task.name,
                    task_dir=task_dir,
                    run_script_relpath=str(pathlib.Path(task.name) / "run.sh"),
                    run_script_abspath=run_script_path,
                    eval_image=eval_image,
                )
            )

        if dry_run:
            print(bold(cyan("\nDRY RUN: Ray scripts prepared")))
            print(f"Invocation directory: {invocation_dir}")
            if is_potentially_unsafe:
                print(
                    red(
                        "\nFound `pre_cmd` which carries security risk. "
                        "When running without --dry-run, set NEMO_EVALUATOR_TRUST_PRE_CMD=1."
                    )
                )
            check_unlisted_tasks_safeguard(unlisted_task_names, dry_run=True)
            return invocation_id

        check_unlisted_tasks_safeguard(unlisted_task_names, dry_run=False)
        if (
            is_potentially_unsafe
            and os.environ.get("NEMO_EVALUATOR_TRUST_PRE_CMD") != "1"
        ):
            raise AttributeError(
                "Untrusted command found in config, make sure you trust and set NEMO_EVALUATOR_TRUST_PRE_CMD=1."
            )

        db = ExecutionDB()
        submission_mode = str(cfg.execution.get("submission_mode", "jobs_api"))
        if submission_mode == "rayjob_manifest":
            RayExecutor._generate_rayjob_manifests(cfg, invocation_dir, task_specs, db)
            print(
                bold(
                    cyan(
                        f"\nGenerated {len(task_specs)} RayJob manifest(s) for invocation {invocation_id}"
                    )
                )
            )
            return invocation_id

        client = _create_jobs_client(str(cfg.execution.jobs_api_url))
        runtime_env = _build_runtime_env(
            base_dir=invocation_dir,
            runtime_env_working_dir=cfg.execution.get("runtime_env_working_dir"),
            max_parallel_tasks=cfg.execution.get("max_parallel_tasks"),
        )

        submission_errors: list[str] = []
        for task_spec in task_specs:
            try:
                submission_id = _submit_ray_job(
                    client=client,
                    entrypoint=f"bash {shlex.quote(task_spec.run_script_relpath)}",
                    runtime_env=runtime_env,
                    metadata={
                        "invocation_id": invocation_id,
                        "job_id": task_spec.job_id,
                        "task_name": task_spec.task_name,
                    },
                    entrypoint_num_cpus=int(cfg.execution.get("task_num_cpus", 1)),
                )
                task_spec.ray_submission_id = submission_id
                task_spec.status_detail_raw = "PENDING"
            except Exception as e:
                task_spec.submission_error = str(e)
                task_spec.status_detail_raw = "FAILED_SUBMISSION"
                submission_errors.append(
                    f"{task_spec.task_name} ({task_spec.job_id}): {task_spec.submission_error}"
                )

            db.write_job(
                JobData(
                    invocation_id=invocation_id,
                    job_id=task_spec.job_id,
                    timestamp=time.time(),
                    executor="ray",
                    data={
                        "output_dir": str(task_spec.task_dir),
                        "ray_submission_id": task_spec.ray_submission_id,
                        "ray_task_name": task_spec.task_name,
                        "ray_dashboard_url": str(cfg.execution.jobs_api_url),
                        "remote_rundir_path": str(task_spec.task_dir),
                        "status_detail_raw": task_spec.status_detail_raw,
                        "submission_mode": submission_mode,
                        "submission_error": task_spec.submission_error,
                        "eval_image": task_spec.eval_image,
                    },
                    config=_cfg_to_job_config(cfg),
                )
            )

        if submission_errors:
            raise RuntimeError(
                "One or more Ray task submissions failed:\n- "
                + "\n- ".join(submission_errors)
            )
        return invocation_id

    @staticmethod
    def _generate_rayjob_manifests(
        cfg: DictConfig,
        invocation_dir: pathlib.Path,
        task_specs: list[_RayTaskSpec],
        db: ExecutionDB,
    ) -> None:
        rayjob_cfg = cfg.execution.get("rayjob") or {}
        namespace = rayjob_cfg.get("namespace")
        service_account_name = rayjob_cfg.get("service_account_name")
        image = rayjob_cfg.get("image")
        if not namespace or not service_account_name or not image:
            raise ValueError(
                "execution.rayjob.namespace, execution.rayjob.service_account_name, and execution.rayjob.image are required for submission_mode=rayjob_manifest."
            )

        prefix = rayjob_cfg.get("name_prefix", "nel-ray")
        ttl = int(rayjob_cfg.get("ttl_seconds_after_finished", 86400))
        manifest_root = rayjob_cfg.get("output_manifest_path")
        if manifest_root:
            manifest_root_path = pathlib.Path(manifest_root).expanduser().resolve()
            manifest_root_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_dir = (
                manifest_root_path
                if manifest_root_path.is_dir()
                else manifest_root_path.parent
            )
        else:
            manifest_dir = invocation_dir
        manifest_dir.mkdir(parents=True, exist_ok=True)

        for idx, task_spec in enumerate(task_specs):
            ray_job_name = f"{prefix}-{task_spec.task_name.replace('_', '-')}-{task_spec.job_id[-4:]}"
            manifest = _build_rayjob_manifest(
                ray_job_name=ray_job_name,
                namespace=namespace,
                service_account_name=service_account_name,
                image=image,
                entrypoint=f"bash {task_spec.run_script_relpath}",
                ttl_seconds_after_finished=ttl,
            )
            manifest_path = (
                manifest_dir / f"{idx:02d}-{task_spec.task_name}-rayjob.yaml"
            )
            manifest_path.write_text(
                yaml.safe_dump(manifest, sort_keys=False, default_flow_style=False)
            )
            task_spec.ray_job_name = ray_job_name
            logger.info(
                "Generated RayJob manifest",
                task_name=task_spec.task_name,
                path=str(manifest_path),
                ray_job_name=ray_job_name,
            )

            db.write_job(
                JobData(
                    invocation_id=task_spec.job_id.split(".")[0],
                    job_id=task_spec.job_id,
                    timestamp=time.time(),
                    executor="ray",
                    data={
                        "output_dir": str(task_spec.task_dir),
                        "ray_submission_id": None,
                        "ray_task_name": task_spec.task_name,
                        "ray_job_name": ray_job_name,
                        "ray_dashboard_url": str(cfg.execution.get("jobs_api_url", "")),
                        "remote_rundir_path": str(task_spec.task_dir),
                        "status_detail_raw": "MANIFEST_GENERATED",
                        "submission_mode": "rayjob_manifest",
                        "rayjob_manifest_path": str(manifest_path),
                        "eval_image": task_spec.eval_image,
                    },
                    config=_cfg_to_job_config(cfg),
                )
            )

    @staticmethod
    def _validate_config(cfg: DictConfig) -> None:
        if cfg.deployment.type != "none":
            raise ValueError(
                "Ray executor currently supports deployment.type=none only. Provide an existing OpenAI-compatible endpoint in target.api_endpoint."
            )
        submission_mode = str(cfg.execution.get("submission_mode", "jobs_api"))
        if submission_mode not in {"jobs_api", "rayjob_manifest"}:
            raise ValueError(
                f"Unknown submission_mode={submission_mode!r}. Expected 'jobs_api' or 'rayjob_manifest'."
            )
        if submission_mode == "jobs_api" and not cfg.execution.get("jobs_api_url"):
            raise ValueError(
                "execution.jobs_api_url is required for submission_mode=jobs_api."
            )

    @staticmethod
    def get_status(id: str) -> list[ExecutionStatus]:
        db = ExecutionDB()
        if "." not in id:
            jobs = db.get_jobs(id)
            return RayExecutor._get_status_for_invocation(jobs, db)

        job_data = db.get_job(id)
        if job_data is None or job_data.executor != "ray":
            return []
        return [RayExecutor._get_status_for_job(id, job_data, db)]

    @staticmethod
    def _get_status_for_invocation(
        jobs: dict[str, JobData],
        db: ExecutionDB,
    ) -> list[ExecutionStatus]:
        statuses: list[ExecutionStatus] = []
        jobs_by_url: dict[str, list[tuple[str, JobData]]] = {}

        for job_id, job_data in jobs.items():
            if job_data.executor != "ray":
                continue

            jobs_api_url = (
                (job_data.config or {}).get("execution", {}).get("jobs_api_url")
            )
            if jobs_api_url:
                jobs_by_url.setdefault(str(jobs_api_url), []).append((job_id, job_data))
                continue

            statuses.append(RayExecutor._get_status_for_job(job_id, job_data, db))

        for jobs_api_url, grouped_jobs in jobs_by_url.items():
            try:
                raw_statuses = _list_job_statuses(_create_jobs_client(jobs_api_url))
            except Exception:
                statuses.extend(
                    _failure_status(job_id, str(job_data.data["output_dir"]))
                    for job_id, job_data in grouped_jobs
                )
                continue

            for job_id, job_data in grouped_jobs:
                statuses.append(
                    RayExecutor._get_status_for_job(
                        job_id,
                        job_data,
                        db,
                        raw_statuses=raw_statuses,
                    )
                )

        return statuses

    @staticmethod
    def _get_status_for_job(
        job_id: str,
        job_data: JobData,
        db: ExecutionDB,
        raw_statuses: dict[str, str] | None = None,
    ) -> ExecutionStatus:
        if job_data.data.get("killed", False):
            return _status_with_progress(
                job_id=job_id,
                state=ExecutionState.KILLED,
                output_dir=str(job_data.data["output_dir"]),
            )

        submission_mode = job_data.data.get("submission_mode", "jobs_api")
        ray_submission_id = job_data.data.get("ray_submission_id")
        if submission_mode == "rayjob_manifest" and not ray_submission_id:
            return _status_with_progress(
                job_id=job_id,
                state=ExecutionState.PENDING,
                output_dir=str(job_data.data["output_dir"]),
            )
        if not ray_submission_id:
            state = (
                ExecutionState.FAILED
                if job_data.data.get("submission_error")
                else ExecutionState.PENDING
            )
            return _status_with_progress(
                job_id=job_id,
                state=state,
                output_dir=str(job_data.data["output_dir"]),
            )

        jobs_api_url = (job_data.config or {}).get("execution", {}).get("jobs_api_url")
        if not jobs_api_url:
            return ExecutionStatus(id=job_id, state=ExecutionState.FAILED)

        try:
            raw_status = (
                raw_statuses.get(str(ray_submission_id))
                if raw_statuses is not None
                else None
            )
            if raw_status is None:
                client = _create_jobs_client(str(jobs_api_url))
                raw_status = _ray_status_to_string(
                    client.get_job_status(str(ray_submission_id))
                ).upper()
        except Exception:
            return _failure_status(job_id, str(job_data.data["output_dir"]))

        mapped_state = RayExecutor._map_ray_state_to_execution_state(raw_status)
        if job_data.data.get("status_detail_raw") != raw_status:
            job_data.data["status_detail_raw"] = raw_status
            db.write_job(job_data)

        return _status_with_progress(
            job_id=job_id,
            state=mapped_state,
            output_dir=str(job_data.data["output_dir"]),
        )

    @staticmethod
    def _map_ray_state_to_execution_state(ray_status: str) -> ExecutionState:
        state = str(ray_status).upper()
        if state in {"PENDING"}:
            return ExecutionState.PENDING
        if state in {"RUNNING"}:
            return ExecutionState.RUNNING
        if state in {"SUCCEEDED"}:
            return ExecutionState.SUCCESS
        if state in {"STOPPED", "CANCELED", "CANCELLED"}:
            return ExecutionState.KILLED
        if state in {"FAILED"}:
            return ExecutionState.FAILED
        return ExecutionState.FAILED

    @staticmethod
    def resume_job(job_id: str) -> None:
        db = ExecutionDB()
        job = db.get_job(job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        if job.executor != "ray":
            raise ValueError(
                f"Job {job_id} is not a ray job (executor: {job.executor})"
            )

        cfg_dict = job.config or {}
        exec_cfg = cfg_dict.get("execution", {})
        mode = exec_cfg.get("submission_mode", "jobs_api")
        task_dir = pathlib.Path(job.data["output_dir"])
        invocation_dir = task_dir.parent

        if mode == "rayjob_manifest":
            rayjob_cfg = exec_cfg.get("rayjob", {})
            namespace = rayjob_cfg.get("namespace")
            service_account_name = rayjob_cfg.get("service_account_name")
            image = rayjob_cfg.get("image")
            if not namespace or not service_account_name or not image:
                raise ValueError(
                    "Cannot resume rayjob_manifest task: missing execution.rayjob namespace/service_account_name/image in stored config."
                )
            task_name = job.data.get("ray_task_name") or task_dir.name
            prefix = rayjob_cfg.get("name_prefix", "nel-ray")
            ts = int(time.time())
            ray_job_name = f"{prefix}-{task_name.replace('_', '-')}-r{ts}"
            manifest = _build_rayjob_manifest(
                ray_job_name=ray_job_name,
                namespace=namespace,
                service_account_name=service_account_name,
                image=image,
                entrypoint=f"bash {task_name}/run.sh",
                ttl_seconds_after_finished=int(
                    rayjob_cfg.get("ttl_seconds_after_finished", 86400)
                ),
            )
            manifest_path = task_dir / f"rayjob.resume-{ts}.yaml"
            manifest_path.write_text(
                yaml.safe_dump(manifest, sort_keys=False, default_flow_style=False)
            )
            job.data["rayjob_manifest_path"] = str(manifest_path)
            job.data["ray_job_name"] = ray_job_name
            job.data["resumed_at"] = time.time()
            job.data.pop("killed", None)
            job.data["status_detail_raw"] = "MANIFEST_GENERATED"
            db.write_job(job)
            return

        jobs_api_url = exec_cfg.get("jobs_api_url")
        if not jobs_api_url:
            raise ValueError("Cannot resume ray job: execution.jobs_api_url missing.")
        if not (task_dir / "run.sh").exists():
            raise FileNotFoundError(f"run.sh not found in {task_dir}")

        runtime_env = _build_runtime_env(
            base_dir=invocation_dir,
            runtime_env_working_dir=exec_cfg.get("runtime_env_working_dir"),
        )

        client = _create_jobs_client(str(jobs_api_url))
        task_name = job.data.get("ray_task_name") or task_dir.name
        submission_id = _submit_ray_job(
            client=client,
            entrypoint=f"bash {shlex.quote(str(pathlib.Path(task_name) / 'run.sh'))}",
            runtime_env=runtime_env,
            metadata={
                "invocation_id": job.invocation_id,
                "job_id": job.job_id,
                "task_name": task_name,
                "resumed": "true",
            },
            entrypoint_num_cpus=int(exec_cfg.get("task_num_cpus", 1)),
        )
        job.data["ray_submission_id"] = submission_id
        job.data["resumed_at"] = time.time()
        job.data.pop("killed", None)
        job.data["status_detail_raw"] = "PENDING"
        job.data["submission_error"] = None
        db.write_job(job)

    @staticmethod
    def kill_job(job_id: str) -> None:
        db = ExecutionDB()
        job_data = db.get_job(job_id)
        if job_data is None:
            raise ValueError(f"Job {job_id} not found")
        if job_data.executor != "ray":
            raise ValueError(
                f"Job {job_id} is not a ray job (executor: {job_data.executor})"
            )

        submission_mode = job_data.data.get("submission_mode", "jobs_api")
        ray_submission_id = job_data.data.get("ray_submission_id")
        if submission_mode == "rayjob_manifest" and not ray_submission_id:
            job_data.data["killed"] = True
            db.write_job(job_data)
            return

        jobs_api_url = (job_data.config or {}).get("execution", {}).get("jobs_api_url")
        if not jobs_api_url or not ray_submission_id:
            current_status = RayExecutor.get_status(job_id)
            status = current_status[0].state if current_status else None
            msg = RayExecutor.get_kill_failure_message(
                job_id, f"ray_submission_id: {ray_submission_id}", status
            )
            raise RuntimeError(msg)

        client = _create_jobs_client(str(jobs_api_url))
        try:
            stopped = bool(client.stop_job(str(ray_submission_id)))
        except Exception:
            stopped = False

        if stopped:
            job_data.data["killed"] = True
            job_data.data["status_detail_raw"] = "STOPPED"
            db.write_job(job_data)
            return

        status = None
        try:
            raw_status = _ray_status_to_string(
                client.get_job_status(str(ray_submission_id))
            ).upper()
            status = RayExecutor._map_ray_state_to_execution_state(raw_status)
            if status == ExecutionState.KILLED:
                job_data.data["killed"] = True
                job_data.data["status_detail_raw"] = raw_status
                db.write_job(job_data)
                return
        except Exception:
            current_status = RayExecutor.get_status(job_id)
            status = current_status[0].state if current_status else None

        msg = RayExecutor.get_kill_failure_message(
            job_id, f"ray_submission_id: {ray_submission_id}", status
        )
        raise RuntimeError(msg)


def _build_run_script(
    *,
    task_name: str,
    eval_factory_command: str,
    eval_factory_command_debug: str,
    eval_reexport_cmd: str,
    task_timeout_s: int | None,
) -> str:
    timeout_prefix = ""
    if task_timeout_s is not None:
        timeout_prefix = f"timeout --preserve-status {int(task_timeout_s)}s "

    command = (
        f"{timeout_prefix}bash -lc {shlex.quote(eval_factory_command)}"
        if timeout_prefix
        else f"bash -lc {shlex.quote(eval_factory_command)}"
    )
    debug_comment = "\n".join(
        [f"# Task: {task_name}"]
        + [f"# {line}" for line in eval_factory_command_debug.splitlines()]
    )
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "mkdir -p logs artifacts\n"
        "touch logs/stdout.log logs/stderr.log\n"
        'exec > >(tee -a "logs/stdout.log") 2> >(tee -a "logs/stderr.log" >&2)\n\n'
        'echo "$(date +%s)" > logs/stage.pre-start\n'
        'if [[ -f ".secrets.env" ]]; then\n'
        '  source ".secrets.env"\n'
        "fi\n"
    )
    if eval_reexport_cmd:
        script += f"{eval_reexport_cmd}\n"
    script += (
        'echo "$(date +%s)" > logs/stage.running\n\n'
        f"{debug_comment}\n\n"
        "set +e\n"
        f"{command}\n"
        "exit_code=$?\n"
        "set -e\n\n"
        'echo "$(date +%s) ${exit_code}" > logs/stage.exit\n'
        "exit ${exit_code}\n"
    )
    return script


def _get_progress(artifacts_dir: pathlib.Path) -> int | None:
    progress_filepath = artifacts_dir / "progress"
    if not progress_filepath.exists():
        return None
    progress_str = progress_filepath.read_text().strip()
    try:
        return int(progress_str)
    except ValueError:
        return None
