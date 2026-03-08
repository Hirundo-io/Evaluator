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
"""Tests for RayExecutor implementation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from omegaconf import OmegaConf

from nemo_evaluator_launcher.common.execdb import ExecutionDB, JobData
from nemo_evaluator_launcher.common.helpers import CmdAndReadableComment
from nemo_evaluator_launcher.executors.base import ExecutionState
from nemo_evaluator_launcher.executors.ray.executor import (
    RayExecutor,
    _build_run_script,
    _get_progress,
)


def _build_cfg(tmp_path: Path, *, submission_mode: str = "jobs_api"):
    return OmegaConf.create(
        {
            "deployment": {"type": "none"},
            "execution": {
                "type": "ray",
                "jobs_api_url": "http://ray-head-svc:8265",
                "submission_mode": submission_mode,
                "output_dir": str(tmp_path / "ray-output"),
                "task_num_cpus": 1,
                "task_timeout_s": None,
                "poll_interval_s": 1,
                "rayjob": {
                    "namespace": "eval",
                    "name_prefix": "nel-ray",
                    "service_account_name": "nel-eval",
                    "image": "rayproject/ray:latest",
                    "ttl_seconds_after_finished": 3600,
                    "output_manifest_path": None,
                },
            },
            "target": {
                "api_endpoint": {
                    "url": "https://example.com/v1/chat/completions",
                    "model_id": "test-model",
                    "api_key_name": "OPENAI_API_KEY",
                }
            },
            "evaluation": {
                "tasks": [
                    {
                        "name": "ifeval",
                        "nemo_evaluator_config": {
                            "config": {"params": {"temperature": 0.0}}
                        },
                    }
                ]
            },
        }
    )


@pytest.fixture(autouse=True)
def _set_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


class TestRayExecutor:
    def test_execute_eval_jobs_api_success(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="jobs_api")
        with (
            patch(
                "nemo_evaluator_launcher.executors.ray.executor.get_task_definition_for_job"
            ) as mock_task_def,
            patch(
                "nemo_evaluator_launcher.executors.ray.executor.get_eval_factory_command"
            ) as mock_eval_factory_cmd,
            patch(
                "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
            ) as mock_create_jobs_client,
        ):
            mock_task_def.return_value = {
                "task": "ifeval",
                "endpoint_type": "openai",
                "container": "nvcr.io/nvidia/ifeval:latest",
            }
            mock_eval_factory_cmd.return_value = CmdAndReadableComment(
                cmd="echo ray-exec",
                debug="# ray debug command",
                is_potentially_unsafe=False,
            )
            mock_sdk_client = Mock()
            mock_sdk_client.submit_job.return_value = "ray-sub-1"
            mock_create_jobs_client.return_value = mock_sdk_client

            invocation_id = RayExecutor.execute_eval(cfg, dry_run=False)
            jobs = ExecutionDB().get_jobs(invocation_id)
            assert len(jobs) == 1
            jd = next(iter(jobs.values()))
            assert jd.executor == "ray"
            assert jd.data["ray_submission_id"] == "ray-sub-1"
            assert jd.data["ray_task_name"] == "ifeval"
            assert Path(jd.data["output_dir"]).exists()

    def test_execute_eval_rayjob_manifest_mode(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="rayjob_manifest")
        with (
            patch(
                "nemo_evaluator_launcher.executors.ray.executor.get_task_definition_for_job"
            ) as mock_task_def,
            patch(
                "nemo_evaluator_launcher.executors.ray.executor.get_eval_factory_command"
            ) as mock_eval_factory_cmd,
        ):
            mock_task_def.return_value = {
                "task": "ifeval",
                "endpoint_type": "openai",
                "container": "nvcr.io/nvidia/ifeval:latest",
            }
            mock_eval_factory_cmd.return_value = CmdAndReadableComment(
                cmd="echo ray-exec",
                debug="# ray debug command",
                is_potentially_unsafe=False,
            )

            invocation_id = RayExecutor.execute_eval(cfg, dry_run=False)
            jobs = ExecutionDB().get_jobs(invocation_id)
            assert len(jobs) == 1
            jd = next(iter(jobs.values()))
            assert jd.data["ray_submission_id"] is None
            assert jd.data["submission_mode"] == "rayjob_manifest"
            assert Path(jd.data["rayjob_manifest_path"]).exists()
            assert jd.data["ray_job_name"].startswith("nel-ray-")

    def test_get_status_maps_running(self, tmp_path: Path):
        invocation_id = "aaaabbbbccccdddd"
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "ifeval"),
                    "ray_submission_id": "ray-sub-2",
                    "status_detail_raw": "PENDING",
                    "submission_mode": "jobs_api",
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )
        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            mock_sdk_client = Mock()
            mock_sdk_client.get_job_status.return_value = "RUNNING"
            mock_create_jobs_client.return_value = mock_sdk_client
            status = RayExecutor.get_status(job_id)
        assert len(status) == 1
        assert status[0].state == ExecutionState.RUNNING

    def test_get_status_for_invocation_batches_sdk_lookup(self, tmp_path: Path):
        invocation_id = "batchbatchbatch12"
        db = ExecutionDB()
        for idx, submission_id in enumerate(["ray-sub-1", "ray-sub-2"]):
            db.write_job(
                JobData(
                    invocation_id=invocation_id,
                    job_id=f"{invocation_id}.{idx}",
                    timestamp=0.0,
                    executor="ray",
                    data={
                        "output_dir": str(tmp_path / f"ifeval-{idx}"),
                        "ray_submission_id": submission_id,
                        "status_detail_raw": "PENDING",
                        "submission_mode": "jobs_api",
                    },
                    config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
                )
            )

        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            mock_sdk_client = Mock()
            mock_sdk_client.list_jobs.return_value = [
                {"job_id": "ray-sub-1", "status": "RUNNING"},
                {"job_id": "ray-sub-2", "status": "SUCCEEDED"},
            ]
            mock_create_jobs_client.return_value = mock_sdk_client

            statuses = RayExecutor.get_status(invocation_id)

        assert len(statuses) == 2
        assert {status.id for status in statuses} == {
            f"{invocation_id}.0",
            f"{invocation_id}.1",
        }
        assert {status.state for status in statuses} == {
            ExecutionState.RUNNING,
            ExecutionState.SUCCESS,
        }
        mock_sdk_client.list_jobs.assert_called_once()
        mock_sdk_client.get_job_status.assert_not_called()

    def test_get_status_for_invocation_falls_back_for_missing_submission_id(
        self, tmp_path: Path
    ):
        invocation_id = "fallbackfallback1"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=f"{invocation_id}.0",
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "pending"),
                    "ray_submission_id": None,
                    "submission_mode": "jobs_api",
                    "submission_error": None,
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=f"{invocation_id}.1",
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "failed"),
                    "ray_submission_id": None,
                    "submission_mode": "jobs_api",
                    "submission_error": "submit failed",
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )

        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            mock_sdk_client = Mock()
            mock_sdk_client.list_jobs.return_value = []
            mock_create_jobs_client.return_value = mock_sdk_client

            statuses = {
                status.id: status.state
                for status in RayExecutor.get_status(invocation_id)
            }

        assert statuses[f"{invocation_id}.0"] == ExecutionState.PENDING
        assert statuses[f"{invocation_id}.1"] == ExecutionState.FAILED

    def test_kill_job_marks_killed(self, tmp_path: Path):
        invocation_id = "1111222233334444"
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "ifeval"),
                    "ray_submission_id": "ray-sub-3",
                    "submission_mode": "jobs_api",
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )
        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            mock_sdk_client = Mock()
            mock_sdk_client.stop_job.return_value = True
            mock_create_jobs_client.return_value = mock_sdk_client
            RayExecutor.kill_job(job_id)

        latest = ExecutionDB().get_job(job_id)
        assert latest is not None
        assert latest.data["killed"] is True

    def test_kill_job_marks_killed_when_backend_already_stopped(self, tmp_path: Path):
        invocation_id = "1111222233334445"
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "ifeval"),
                    "ray_submission_id": "ray-sub-4",
                    "submission_mode": "jobs_api",
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )
        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            mock_sdk_client = Mock()
            mock_sdk_client.stop_job.side_effect = RuntimeError("stop failed")
            mock_sdk_client.get_job_status.return_value = "STOPPED"
            mock_create_jobs_client.return_value = mock_sdk_client

            RayExecutor.kill_job(job_id)

        latest = ExecutionDB().get_job(job_id)
        assert latest is not None
        assert latest.data["killed"] is True
        assert latest.data["status_detail_raw"] == "STOPPED"

    def test_resume_job_submits_new_submission(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="jobs_api")
        invocation_id = "99990000aaaabbbb"
        task_dir = (
            tmp_path / "ray-output" / "20260101_000000-99990000aaaabbbb" / "ifeval"
        )
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "run.sh").write_text("#!/usr/bin/env bash\necho ok\n")

        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(task_dir),
                    "ray_submission_id": "old-submission",
                    "ray_task_name": "ifeval",
                    "submission_mode": "jobs_api",
                },
                config=OmegaConf.to_object(cfg),
            )
        )

        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            mock_sdk_client = Mock()
            mock_sdk_client.submit_job.return_value = "new-submission"
            mock_create_jobs_client.return_value = mock_sdk_client
            RayExecutor.resume_job(job_id)

        latest = ExecutionDB().get_job(job_id)
        assert latest is not None
        assert latest.data["ray_submission_id"] == "new-submission"
        assert latest.data["submission_error"] is None
        assert "resumed_at" in latest.data

    def test_jobs_api_url_required_for_jobs_api_mode(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="jobs_api")
        cfg.execution.jobs_api_url = None
        with pytest.raises(ValueError, match="execution.jobs_api_url is required"):
            RayExecutor.execute_eval(cfg, dry_run=False)

    def test_execute_eval_raises_on_submission_failure(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="jobs_api")
        with (
            patch(
                "nemo_evaluator_launcher.executors.ray.executor.get_task_definition_for_job"
            ) as mock_task_def,
            patch(
                "nemo_evaluator_launcher.executors.ray.executor.get_eval_factory_command"
            ) as mock_eval_factory_cmd,
            patch(
                "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
            ) as mock_create_jobs_client,
        ):
            mock_task_def.return_value = {
                "task": "ifeval",
                "endpoint_type": "openai",
                "container": "nvcr.io/nvidia/ifeval:latest",
            }
            mock_eval_factory_cmd.return_value = CmdAndReadableComment(
                cmd="echo ray-exec",
                debug="# ray debug command",
                is_potentially_unsafe=False,
            )
            mock_sdk_client = Mock()
            mock_sdk_client.submit_job.side_effect = RuntimeError("failed")
            mock_create_jobs_client.return_value = mock_sdk_client

            with pytest.raises(
                RuntimeError, match="One or more Ray task submissions failed"
            ):
                RayExecutor.execute_eval(cfg, dry_run=False)

            jobs = ExecutionDB().get_all_jobs()
            assert len(jobs) == 1
            jd = next(iter(jobs.values()))
            assert jd.data["status_detail_raw"] == "FAILED_SUBMISSION"
            assert jd.data["submission_error"] is not None

    def test_validate_config_rejects_unknown_submission_mode(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path)
        cfg.execution.submission_mode = "bad_mode"
        with pytest.raises(ValueError, match="Unknown submission_mode"):
            RayExecutor.execute_eval(cfg, dry_run=False)

    def test_validate_config_rejects_non_none_deployment(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path)
        cfg.deployment.type = "helm"
        with pytest.raises(ValueError, match="deployment.type=none only"):
            RayExecutor.execute_eval(cfg, dry_run=False)

    def test_get_status_manifest_mode_without_submission_id_is_pending(
        self, tmp_path: Path
    ):
        invocation_id = "cafebabecafebabe"
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "ifeval"),
                    "submission_mode": "rayjob_manifest",
                    "ray_submission_id": None,
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )

        status = RayExecutor.get_status(job_id)
        assert len(status) == 1
        assert status[0].state == ExecutionState.PENDING

    def test_get_status_missing_jobs_api_url_is_failed(self, tmp_path: Path):
        invocation_id = "abcdabcdabcdabcd"
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "ifeval"),
                    "submission_mode": "jobs_api",
                    "ray_submission_id": "ray-sub",
                },
                config={"execution": {}},
            )
        )

        status = RayExecutor.get_status(job_id)
        assert len(status) == 1
        assert status[0].state == ExecutionState.FAILED

    def test_kill_job_manifest_mode_marks_killed_without_api_call(self, tmp_path: Path):
        invocation_id = "deadbeefdeadbeef"
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(tmp_path / "ifeval"),
                    "submission_mode": "rayjob_manifest",
                    "ray_submission_id": None,
                },
                config={"execution": {"jobs_api_url": "http://ray-head-svc:8265"}},
            )
        )

        with patch(
            "nemo_evaluator_launcher.executors.ray.executor._create_jobs_client"
        ) as mock_create_jobs_client:
            RayExecutor.kill_job(job_id)

        mock_create_jobs_client.assert_not_called()
        latest = ExecutionDB().get_job(job_id)
        assert latest is not None
        assert latest.data["killed"] is True

    def test_resume_job_manifest_mode_writes_resume_manifest(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="rayjob_manifest")
        invocation_id = "1234123412341234"
        task_dir = (
            tmp_path / "ray-output" / "20260101_000000-1234123412341234" / "ifeval"
        )
        task_dir.mkdir(parents=True, exist_ok=True)
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(task_dir),
                    "ray_task_name": "ifeval",
                    "submission_mode": "rayjob_manifest",
                },
                config=OmegaConf.to_object(cfg),
            )
        )

        RayExecutor.resume_job(job_id)

        latest = ExecutionDB().get_job(job_id)
        assert latest is not None
        assert latest.data["status_detail_raw"] == "MANIFEST_GENERATED"
        assert latest.data["ray_job_name"].startswith("nel-ray-ifeval-r")
        assert Path(latest.data["rayjob_manifest_path"]).exists()

    def test_resume_job_raises_if_run_script_missing(self, tmp_path: Path):
        cfg = _build_cfg(tmp_path, submission_mode="jobs_api")
        invocation_id = "2222333344445555"
        task_dir = (
            tmp_path / "ray-output" / "20260101_000000-2222333344445555" / "ifeval"
        )
        task_dir.mkdir(parents=True, exist_ok=True)
        job_id = f"{invocation_id}.0"
        db = ExecutionDB()
        db.write_job(
            JobData(
                invocation_id=invocation_id,
                job_id=job_id,
                timestamp=0.0,
                executor="ray",
                data={
                    "output_dir": str(task_dir),
                    "ray_task_name": "ifeval",
                    "submission_mode": "jobs_api",
                },
                config=OmegaConf.to_object(cfg),
            )
        )

        with pytest.raises(FileNotFoundError, match="run.sh not found"):
            RayExecutor.resume_job(job_id)


class TestRayExecutorHelpers:
    def test_map_ray_state_handles_cancelled_alias(self):
        assert (
            RayExecutor._map_ray_state_to_execution_state("CANCELLED")
            == ExecutionState.KILLED
        )
        assert (
            RayExecutor._map_ray_state_to_execution_state("unknown")
            == ExecutionState.FAILED
        )

    def test_build_run_script_includes_timeout_and_reexport(self):
        script = _build_run_script(
            task_name="ifeval",
            eval_factory_command="echo hi",
            eval_factory_command_debug="debug command",
            eval_reexport_cmd="export KEY=value",
            task_timeout_s=30,
        )
        assert "timeout --preserve-status 30s" in script
        assert "export KEY=value" in script
        assert "# Task: ifeval" in script

    def test_get_progress_reads_valid_int_and_handles_invalid(self, tmp_path: Path):
        artifacts = tmp_path / "artifacts"
        artifacts.mkdir(parents=True)
        progress_file = artifacts / "progress"

        progress_file.write_text("42\n")
        assert _get_progress(artifacts) == 42

        progress_file.write_text("not-an-int")
        assert _get_progress(artifacts) is None
