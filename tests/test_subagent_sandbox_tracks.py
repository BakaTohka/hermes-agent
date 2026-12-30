"""delegate_task terminal sandbox tracks (site-local patch F, agent/subagent_sandbox*.py).

Pure-stdlib unittest so it also runs outside pytest: ``python3 tests/test_subagent_sandbox_tracks.py``.
No Docker needed: the container is a fake ``docker`` script on PATH.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if sys.path[0] != str(PROJECT_ROOT):  # the repo's `agent` package must win over any site-packages one
    sys.path.insert(0, str(PROJECT_ROOT))

from types import SimpleNamespace

HOME = "/tmp/hermes-home"  # a fake HERMES_HOME; nothing here has to exist
WORKSPACE = os.path.join(HOME, "sandbox-workspace")


def _container_json(*, user="sandbox", privileged=False, mounts=None, running=True):
    return json.dumps([{
        "State": {"Running": running},
        "Config": {"User": user},
        "HostConfig": {"Privileged": privileged},
        "Mounts": mounts if mounts is not None else [
            {"Source": WORKSPACE, "Destination": "/workspace", "Type": "bind"}],
    }])


class _SandboxCase(unittest.TestCase):
    def setUp(self):
        import logging

        import agent.subagent_sandbox as sb
        import agent.subagent_sandbox_docker as dk
        logging.disable(logging.CRITICAL)  # the refusal paths under test log warn-once lines
        self.addCleanup(logging.disable, logging.NOTSET)
        self.sb, self.dk = sb, dk
        self._saved = {
            name: getattr(sb, name) for name in ("_config_default", "_config_user", "_resolve")
        }
        sb._WARNED.clear()
        dk._WARNED.clear()
        self._mode_token = None
        self._child_token = None
        # This test process may itself be a delegated child (env marker): scrub it so "main session"
        # cases really are main-session cases.
        import agent.delegation_context as dc
        self._marker = os.environ.pop(dc.DELEGATED_CHILD_ENV_MARKER, None)

    def tearDown(self):
        sb, dk = self.sb, self.dk
        for name, value in self._saved.items():
            setattr(sb, name, value)
        dk._cache = (0.0, None)
        sb._cache = (0.0, None)
        import agent.delegation_context as dc

        if self._child_token is not None:
            dc._DELEGATED_CHILD_CONTEXT.reset(self._child_token)
        if self._marker is not None:
            os.environ[dc.DELEGATED_CHILD_ENV_MARKER] = self._marker

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _container_command(host_line: str) -> str:
        """The command the container's shell receives, recovered by parsing the wrapped host line."""
        host = shlex.split(host_line)
        script = host[host.index("-c") + 1]  # `docker exec ... bash -c <script>`
        first = shlex.split(script.split("\n")[0])  # `setsid bash -c '<command>' & __hermes_p=$!`
        return first[first.index("-c") + 1]

    def as_child(self, mode=...):
        import agent.delegation_context as dc
        self._child_token = dc._DELEGATED_CHILD_CONTEXT.set(True)
        if mode is not ...:
            self._mode_token = self.sb._MODE.set(mode)
            self.addCleanup(self.sb._MODE.reset, self._mode_token)

    def docker(self, available: bool):
        import time
        info = {"docker": "/usr/bin/docker", "container": "hermes-sandbox", "workspace": WORKSPACE, "env_file": None}
        self.dk._cache = (time.monotonic(), info if available else None)  # a fresh cache entry: no real `docker inspect`

    def user_track(self, configured: bool):
        self.sb._resolve = lambda: {"user": "hermes-sub", "uid": 1001, "gid": 1001, "home": "/home/hermes-sub",
                                    "shell": "/bin/bash", "setpriv": "/usr/bin/setpriv", "runuser": None} if configured else None


class NormalizeTest(_SandboxCase):
    def test_values(self):
        n = self.sb.normalize_sandbox
        self.assertIsNone(n(None))
        self.assertIsNone(n(""))
        self.assertIsNone(n("  "))
        self.assertEqual(n(" Docker "), "docker")
        self.assertEqual(n("LOCAL"), "local")
        for bad in ("host", "root", True, 1):
            with self.assertRaises(ValueError, msg=repr(bad)):
                n(bad)

    def test_task_list_validation(self):
        from tools.delegate_tool_tasks import _normalize_task_list
        goal = "a sufficiently long goal text"
        ok, err = _normalize_task_list(None, None, [{"goal": goal, "sandbox": "local"}], None, "leaf", 3)
        self.assertIsNone(err)
        self.assertEqual(ok[0]["sandbox"], "local")
        _, err = _normalize_task_list(None, None, [{"goal": goal, "sandbox": "vm"}], None, "leaf", 3)
        self.assertIn("Task 0 sandbox must be one of ['docker', 'local']", err)

    def test_schema_advertises_the_track(self):
        from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA
        prop = DELEGATE_TASK_SCHEMA["parameters"]["properties"]["tasks"]["items"]["properties"]["sandbox"]
        self.assertEqual(prop["enum"], ["docker", "local"])
        self.assertEqual(prop["type"], "string")


class RouteValidationTest(_SandboxCase):
    """delegation 路由校验必须把核心自有的 ``sandbox`` 字段放行（patch F 回归）。"""

    def test_sandbox_is_a_reserved_core_task_parameter(self):
        from agent.delegation_provider import RESERVED_TASK_PARAMETERS
        self.assertIn("sandbox", RESERVED_TASK_PARAMETERS)

    def test_default_backend_accepts_a_task_carrying_sandbox(self):
        """default 后端不声明任何额外参数：sandbox 不得被当成“未声明参数”而拒绝任务。"""
        from agent.subagents.routes import _route_one
        from plugins.delegation.default import DefaultDelegationProvider

        provider = DefaultDelegationProvider()
        for value in ("docker", "local", None):
            task = {"goal": "a task with a sandbox track", "sandbox": value}
            self.assertEqual(_route_one(provider, {}, 0, task, {}), {})

    def test_undeclared_parameters_are_still_refused(self):
        from agent.delegation_provider import DelegationRouteError
        from agent.subagents.routes import _route_one
        from plugins.delegation.default import DefaultDelegationProvider

        with self.assertRaises(DelegationRouteError) as ctx:
            _route_one(DefaultDelegationProvider(), {}, 0, {"goal": "g", "tier": "a"}, {})
        self.assertIn("does not take 'tier'", str(ctx.exception))

    def test_sandbox_never_reaches_the_backends_route_task(self):
        """sandbox 归核心（spawn 时消费），不进入 provider 的 route_task 载荷。"""
        from agent.delegation_provider import DelegationProvider
        from agent.subagents.routes import _route_one

        seen = []

        class Spy(DelegationProvider):
            @property
            def name(self):
                return "spy"

            def route_task(self, task, config):
                seen.append(dict(task))
                return {}

        _route_one(Spy(), {}, 0, {"goal": "g", "sandbox": "docker"}, {})
        self.assertEqual(seen, [{"goal": "g", "context": None, "index": 0}])

    def test_a_provider_cannot_declare_sandbox_as_its_own_parameter(self):
        from agent.delegation_provider import DelegationProvider
        from agent.subagents.routes import _declared_parameters

        class Greedy(DelegationProvider):
            @property
            def name(self):
                return "greedy"

            def task_parameters(self, config):
                return {"sandbox": {"type": "string"}, "tier": {"type": "string"}}

            def route_task(self, task, config):
                return {}

        self.assertEqual(set(_declared_parameters(Greedy(), {})), {"tier"})


class RouteTest(_SandboxCase):
    CMD = "id -un && cat /root/.hermes/keys/SCHEMA.md"

    def test_main_session_is_never_wrapped(self):
        self.sb._config_default = lambda: "docker"
        self.docker(True)
        self.assertEqual(self.sb.wrap_terminal_command(self.CMD, "/root"), self.CMD)

    def test_local_track_runs_on_the_host_unchanged(self):
        self.sb._config_default = lambda: "docker"
        self.docker(True)
        self.as_child("local")
        self.assertEqual(self.sb.wrap_terminal_command(self.CMD, "/root"), self.CMD)

    def test_default_track_is_docker(self):
        self.sb._config_default = lambda: "docker"
        self.docker(True)
        self.as_child()  # a child without a bound track (or one bound to the default)
        out = self.sb.wrap_terminal_command(self.CMD, "/root")
        self.assertIn("docker exec", out)
        self.assertIn("hermes-sandbox", out)
        inner = self._container_command(out)
        self.assertTrue(inner.startswith("printf '%s\\n' '[subagent-sandbox] cwd /root is not under"), inner)  # explained
        self.assertTrue(inner.endswith(self.CMD), inner)  # the command itself rides inside the container shell
        self.assertNotIn("/usr/bin/setpriv", out)
        self.assertIn("not under", out)  # a host cwd outside the workspace is explained to the child

    def test_explicit_docker_fails_closed_when_the_container_is_unusable(self):
        self.sb._config_default = lambda: "local"
        self.docker(False)
        self.user_track(True)
        self.as_child("docker")
        out = self.sb.wrap_terminal_command(self.CMD, "/root")
        self.assertIn("exit 125", out)
        self.assertNotIn("id -un", out)
        self.assertEqual(self.sb.effective_mode(), self.sb._REFUSED)

    def test_default_docker_falls_back_to_the_unprivileged_user_track(self):
        self.sb._config_default = lambda: "docker"
        self.docker(False)
        self.user_track(True)
        self.as_child()
        out = self.sb.wrap_terminal_command(self.CMD, "/root")
        self.assertIn("--reuid 1001", out)
        self.assertNotIn("docker exec", out)

    def test_default_docker_without_any_sandbox_keeps_the_pre_patch_behaviour(self):
        self.sb._config_default = lambda: "docker"
        self.docker(False)
        self.user_track(False)
        self.as_child()
        self.assertIsNone(self.sb.effective_mode())
        self.assertEqual(self.sb.wrap_terminal_command(self.CMD, "/root"), self.CMD)

    def test_config_default_local(self):
        self.sb._config_default = lambda: "local"
        self.docker(True)
        self.sb._resolve = self._saved["_resolve"]
        self.as_child()
        self.assertEqual(self.sb.effective_mode(), "local")

    def test_child_scope_binds_the_track_of_the_built_child(self):
        self.sb._config_default = lambda: "local"
        self.assertEqual(self.sb.effective_mode(), None)  # not a child
        self.as_child()
        with self.sb.child_sandbox_scope(SimpleNamespace(_delegate_sandbox="docker")):
            self.assertEqual(self.sb._MODE.get(), "docker")
        self.assertIsNone(self.sb._MODE.get())
        with self.sb.child_sandbox_scope(SimpleNamespace()):  # a child built before the patch
            self.assertEqual(self.sb.effective_mode(), "local")

    def test_docker_track_maps_an_explicit_workdir_into_the_container(self):
        self.sb._config_default = lambda: "docker"
        self.docker(True)
        self.as_child()
        out = self.sb.wrap_terminal_command("pwd", "/root", workdir=os.path.join(WORKSPACE, "repo"))
        self.assertIn(" exec -w /workspace/repo ", out)
        self.assertNotIn("not under", out)

    def test_child_mode_follows_task_then_config(self):
        self.sb._config_default = lambda: "local"
        self.assertEqual(self.sb.child_mode("docker"), "docker")
        self.assertEqual(self.sb.child_mode(None), "local")
        self.assertEqual(self.sb.child_mode("nonsense"), "local")  # invalid never escalates


class ContainerGuardTest(_SandboxCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.bin = Path(self.tmp.name)
        os.environ["HERMES_HOME"] = HOME
        self._path = os.environ.get("PATH")
        os.environ["PATH"] = f"{self.bin}:{self._path}"
        self.settings = {"container": "hermes-sandbox", "workspace": WORKSPACE, "home": HOME}

    def tearDown(self):
        os.environ["PATH"] = self._path
        self.tmp.cleanup()
        super().tearDown()

    def fake_docker(self, payload: str, exit_code=0):
        script = self.bin / "docker"
        script.write_text(f"#!/bin/sh\nprintf '%s' {shlex.quote(payload)}\nexit {exit_code}\n")
        script.chmod(0o755)

    def test_running_unprivileged_container_with_only_the_workspace_is_accepted(self):
        self.fake_docker(_container_json())
        info = self.dk._inspect(self.settings)
        self.assertEqual(info["container"], "hermes-sandbox")
        self.assertIsNone(info["env_file"])

    def test_refuses_root_stopped_privileged_and_over_mounted_containers(self):
        cases = {
            "root": _container_json(user=""),
            "stopped": _container_json(running=False),
            "privileged": _container_json(privileged=True),
            "keys": _container_json(mounts=[{"Source": os.path.join(HOME, "keys"), "Destination": "/keys"}]),
            "hermes_home": _container_json(mounts=[{"Source": HOME, "Destination": "/h"}]),
            "workspace_sibling": _container_json(mounts=[
                {"Source": WORKSPACE, "Destination": "/workspace"},
                {"Source": os.path.join(HOME, "hermes-agent"), "Destination": "/repo"}]),
            "docker_sock": _container_json(mounts=[{"Source": "/var/run/docker.sock", "Destination": "/var/run/docker.sock"}]),
        }
        for label, payload in cases.items():
            with self.subTest(label):
                self.fake_docker(payload)
                self.assertIsNone(self.dk._inspect(self.settings))
                self.dk._WARNED.clear()

    def test_missing_container_and_broken_docker_are_not_fatal(self):
        self.fake_docker("no such object", exit_code=1)
        self.assertIsNone(self.dk._inspect(self.settings))
        self.fake_docker("not json")
        self.assertIsNone(self.dk._inspect(self.settings))
        self.bin.joinpath("docker").unlink()
        os.environ["PATH"] = str(self.bin)  # no docker CLI anywhere: not fatal either
        self.assertIsNone(self.dk._inspect(self.settings))

    def test_container_cwd_maps_only_the_workspace(self):
        c = self.dk.container_cwd
        self.assertEqual(c(WORKSPACE, WORKSPACE), "/workspace")
        self.assertEqual(c(os.path.join(WORKSPACE, "repo", "src"), WORKSPACE), "/workspace/repo/src")
        self.assertIsNone(c("/root", WORKSPACE))
        self.assertIsNone(c("/root/.hermes/hermes-agent", WORKSPACE))
        self.assertIsNone(c(WORKSPACE + "-evil", WORKSPACE))

    def test_env_file_is_optional_and_warns_when_not_private(self):
        keys = Path(HOME) / "keys"
        self.assertIsNone(self.dk._env_file(self.settings))  # absent: nothing injected, no error
        keys.mkdir(parents=True)
        env = keys / "sandbox.env"
        env.write_text("GITHUB_TOKEN=dummy\n")
        env.chmod(0o600)
        try:
            self.assertEqual(self.dk._env_file(self.settings), str(env))
            self.assertNotIn("env_file_mode", self.dk._WARNED)
            env.chmod(0o644)
            self.assertEqual(self.dk._env_file(self.settings), str(env))  # still injected, but flagged
            self.assertIn("env_file_mode", self.dk._WARNED)
        finally:
            env.unlink()
            keys.rmdir()

    def test_wrap_quotes_everything_and_passes_the_env_file_by_path(self):
        info = {"docker": "/usr/bin/docker", "container": "hermes-sandbox", "workspace": WORKSPACE,
                "home": HOME, "env_file": os.path.join(HOME, "keys", "sandbox.env")}
        cmd = "echo \"$(id -un)\"; rm -rf /tmp/x '$HOME'"
        out = self.dk.wrap(cmd, os.path.join(WORKSPACE, "repo"), info)
        self.assertIn("/usr/bin/docker exec -w /workspace/repo -e HERMES_SANDBOX=docker "
                      "--env-file " + shlex.quote(info["env_file"]) + " hermes-sandbox bash -c ", out)
        inner = self._container_command(out)  # un-nest host line -> container script -> command
        self.assertTrue(inner.endswith(cmd), inner)  # intact: every quote survived the two quoting layers
        self.assertIn("setsid bash -c", out)      # the command gets its own process group ...
        self.assertIn("kill -TERM --", out)       # ... which the detached babysitter kills
        self.assertIn('wait "$__hermes_d"; exit $?', out)
        self.assertNotIn("--privileged", out)
        self.assertNotIn("-u root", out)


class ContinueTest(_SandboxCase):
    def test_resume_spec_keeps_the_track(self):
        from agent.subagents.resumable import _spec
        child = SimpleNamespace(session_id="s1", model="m", _delegate_resume={
            "goal": "g", "context": "c", "toolsets": None, "sandbox": "local", "endpoint": (), "route": None})
        self.assertEqual(_spec(child)["sandbox"], "local")
        child._delegate_resume.pop("sandbox")
        self.assertIsNone(_spec(child)["sandbox"])


class LocalMemoryCapTest(_SandboxCase):
    """local 轨道子代理的 2 GiB 内存硬上限（agent/subagent_sandbox.py memory_capped_argv）。"""

    def _local_child(self):
        self.sb._config_default = lambda: "local"
        self.as_child("local")

    def test_main_session_is_not_capped(self):
        argv = ["bash", "-c", "true"]
        self.assertEqual(self.sb.memory_capped_argv(argv), argv)

    def test_docker_child_is_not_capped(self):
        argv = ["bash", "-c", "true"]
        self.sb._config_default = lambda: "docker"
        self.docker(True)
        self.as_child("docker")
        self.assertEqual(self.sb.memory_capped_argv(argv), argv)

    def test_local_child_gets_systemd_scope_with_exact_2g_cap(self):
        from unittest import mock

        self._local_child()
        with mock.patch.object(self.sb, "_systemd_system_scope_ready", return_value=True), \
             mock.patch.object(self.sb, "_find_systemd_run", return_value="/usr/bin/systemd-run"), \
             mock.patch.object(self.sb, "_systemd_run_no_expand_supported", return_value=True):
            out = self.sb.memory_capped_argv(["bash", "-c", "echo hi"])
        self.assertEqual(out[0], "/usr/bin/systemd-run")
        self.assertIn("--scope", out)
        self.assertIn("--quiet", out)
        self.assertIn("--collect", out)
        self.assertIn("--expand-environment=no", out)
        self.assertIn(f"MemoryMax={self.sb.LOCAL_MEMORY_MAX_BYTES}", out)
        self.assertIn("MemorySwapMax=0", out)
        self.assertEqual(out[-3:], ["bash", "-c", "echo hi"])
        self.assertIn("--", out)

    def test_prlimit_fallback_when_systemd_unavailable(self):
        from unittest import mock

        self._local_child()
        with mock.patch.object(self.sb, "_systemd_system_scope_ready", return_value=False), \
             mock.patch.object(self.sb, "_find_prlimit", return_value="/usr/bin/prlimit"):
            out = self.sb.memory_capped_argv(["bash", "-c", "true"])
        self.assertEqual(out, ["/usr/bin/prlimit", f"--as={self.sb.LOCAL_MEMORY_MAX_BYTES}", "--", "bash", "-c", "true"])

    def test_no_limiter_available_runs_unchanged(self):
        from unittest import mock

        self._local_child()
        self.sb._WARNED.clear()
        with mock.patch.object(self.sb, "_systemd_system_scope_ready", return_value=False), \
             mock.patch.object(self.sb, "_find_prlimit", return_value=None):
            argv = ["bash", "-c", "true"]
            self.assertEqual(self.sb.memory_capped_argv(argv), argv)
        self.assertIn("local_memory", self.sb._WARNED)

    def test_user_scope_argv_carries_exact_memory_limit(self):
        import gateway.systemd_scope as ss

        out = ss._systemd_scope_argv(
            "/usr/bin/systemd-run", "hermes-worker-test", "bash", "-c", "true",
            memory_max_bytes=self.sb.LOCAL_MEMORY_MAX_BYTES)
        self.assertIn(f"MemoryMax={self.sb.LOCAL_MEMORY_MAX_BYTES}", out)
        self.assertIn("MemorySwapMax=0", out)
        # 未指定精确上限时保持原有行为：foreground 无 MemoryMax，worker 用推导上限。
        plain = ss._systemd_scope_argv("/usr/bin/systemd-run", "u", "bash", "-c", "true", memory_max=False)
        self.assertFalse(any(str(x).startswith("MemoryMax=") for x in plain))


class SandboxDockerEnvironmentTest(_SandboxCase):
    """SandboxDockerEnvironment：绑定常驻 hermes-sandbox 的原生 DockerEnvironment 链路。"""

    def _info(self, env_file=None):
        return {"docker": "/usr/bin/docker", "container": "hermes-sandbox", "workspace": WORKSPACE,
                "home": HOME, "env_file": env_file}

    def _make_env(self, env_file=None):
        from unittest import mock
        from agent import subagent_sandbox_docker as dk
        with mock.patch.object(dk, "resolve", return_value=self._info(env_file)), \
             mock.patch.object(dk.SandboxDockerEnvironment, "init_session", return_value=None):
            return dk.SandboxDockerEnvironment(cwd="/workspace", timeout=30, task_id="child-1")

    def test_binds_existing_container_and_disables_host_filesystem(self):
        env = self._make_env()
        self.assertIs(env.uses_host_filesystem, False)
        self.assertEqual(env._container_id, "hermes-sandbox")
        self.assertEqual(env._docker_exe, "/usr/bin/docker")
        self.assertEqual(env._task_id, "child-1")
        self.assertEqual(env.cwd, "/workspace")
        self.assertFalse(env._profile_scoped_passthrough)
        self.assertFalse(env._persist_across_processes)
        self.assertFalse(env._recreate_container())

    def test_run_bash_passes_env_file_only_and_no_host_env(self):
        from unittest import mock
        from agent import subagent_sandbox_docker as dk
        env = self._make_env("/home/x/sandbox.env")
        captured = {}

        def fake_popen(cmd, stdin_data=None, **kw):
            captured["cmd"], captured["kw"] = list(cmd), dict(kw)
            return SimpleNamespace()

        with mock.patch.object(dk, "_popen_bash", side_effect=fake_popen):
            env._run_bash("echo hi", login=False, timeout=5)
        cmd = captured["cmd"]
        self.assertEqual(cmd[:2], ["/usr/bin/docker", "exec"])
        self.assertIn("--env-file", cmd)
        self.assertIn("/home/x/sandbox.env", cmd)
        self.assertIn("hermes-sandbox", cmd)
        self.assertEqual([cmd[i + 1] for i, a in enumerate(cmd) if a == "-e"], ["HERMES_SANDBOX=docker"])
        self.assertEqual(captured["kw"], {})  # 不向 docker 客户端/容器透传宿主 env

    def test_cleanup_never_stops_or_removes_the_shared_container(self):
        from unittest import mock
        from agent import subagent_sandbox_docker as dk
        env = self._make_env()
        calls = []

        def fake_run(argv, *a, **kw):
            calls.append(list(argv))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(dk.SandboxDockerEnvironment, "stop_all_processes", return_value=None) as stop, \
             mock.patch("subprocess.run", side_effect=fake_run), \
             mock.patch("subprocess.Popen", side_effect=AssertionError("cleanup must not spawn")):
            env.cleanup()
        stop.assert_called_once()
        flat = [str(x) for argv in calls for x in argv]
        self.assertNotIn("stop", flat)
        self.assertNotIn("rm", flat)
        self.assertIsNone(env._container_id)

    def test_unavailable_container_fails_closed(self):
        from unittest import mock
        from agent import subagent_sandbox_docker as dk
        with mock.patch.object(dk, "resolve", return_value=None):
            with self.assertRaises(dk.EnvironmentConnectionError):
                dk.SandboxDockerEnvironment(task_id="child-1")


class DockerTrackBackendTest(_SandboxCase):
    """_build_docker_env 仅在 docker 轨道返回 SandboxDockerEnvironment；容器不可用 fail-closed。"""

    def test_docker_track_inactive_in_main_session_and_local_child(self):
        from agent import subagent_sandbox as sb
        self.assertFalse(sb.docker_track_active())
        self.as_child("local")
        self.assertFalse(sb.docker_track_active())

    def test_build_docker_env_returns_sandbox_env_on_docker_track(self):
        from unittest import mock
        from terminal_backends import backends
        from agent import subagent_sandbox_docker as dk
        self.docker(True)
        self.sb._config_default = lambda: "docker"  # ty: ignore[invalid-assignment]
        self.as_child("docker")
        with mock.patch.object(dk.SandboxDockerEnvironment, "init_session", return_value=None):
            env = backends._build_docker_env(
                image="img", cwd="/workspace", timeout=10, cc={}, task_id="child-1", host_cwd=None)
        self.assertIsInstance(env, dk.SandboxDockerEnvironment)

    def test_build_docker_env_fails_closed_when_container_unavailable(self):
        from terminal_backends import backends
        from agent import subagent_sandbox_docker as dk
        self.sb._config_default = lambda: "docker"  # ty: ignore[invalid-assignment]
        self.docker(False)
        self.as_child("docker")
        with self.assertRaises(dk.EnvironmentConnectionError):
            backends._build_docker_env(
                image="img", cwd="/workspace", timeout=10, cc={}, task_id="child-1", host_cwd=None)


class ChildRunDockerTrackTest(_SandboxCase):
    """child_run：docker 轨道注册/清理 per-task override，且不注册宿主容器别名。"""

    def _child(self):
        return SimpleNamespace(
            _delegate_sandbox="docker", _subagent_id="sa-1-abc", session_id="sess-1",
            _delegate_profile_home=None, tool_progress_callback=None,
        )

    def _parent(self):
        return SimpleNamespace(_current_task_id="parent-task")

    def test_seed_workspace_registers_override_and_skips_container_alias(self):
        from unittest import mock
        from agent.subagents.child_run import _ChildRun
        from tools import terminal_tool as tt
        run = _ChildRun(self._child(), self._parent(), 0, "goal", "sa-1-abc", None)
        try:
            with mock.patch("agent.subagents.child_run._create_isolated_worktree", return_value=None), \
                 mock.patch("agent.subagents.resumable.record_start", return_value=None), \
                 mock.patch("agent.subagents.resumable.checkpoint", return_value=None):
                run.seed_workspace()
            self.assertEqual(tt.resolve_task_overrides(run.child_task_id),
                             {"env_type": "docker", "cwd": "/workspace"})
            self.assertEqual(tt.get_session_cwd(run.child_task_id), "/workspace")
            self.assertNotIn(run.child_task_id, tt._container_aliases)
        finally:
            tt.clear_task_env_overrides(run.child_task_id)

    def test_close_resources_clears_override_and_env_cache(self):
        from unittest import mock
        from agent.subagents.child_run import _ChildRun
        from tools import terminal_tool as tt
        run = _ChildRun(self._child(), self._parent(), 0, "goal", "sa-1-abc", None)
        run.child_task_id = "sa-1-abc"
        tt.register_task_env_overrides(run.child_task_id, {"env_type": "docker", "cwd": "/workspace"})

        class FakeEnv:
            _owner_hermes_home = None
            cleaned = False

            def cleanup(self, **kw):
                self.cleaned = True

        fake_env = FakeEnv()
        tt._active_environments[run.child_task_id] = fake_env
        try:
            with mock.patch("agent.subagents.child_run._close_child"), \
                 mock.patch("tools.code_kernel.shutdown_kernels_for_delegated_child"), \
                 mock.patch("agent.relay_runtime.get_runtime", return_value=None), \
                 mock.patch("agent.relay_runtime.current_profile_key", return_value="test"), \
                 mock.patch("agent.relay_runtime.SESSION_COORDINATOR.has_active_turn", return_value=True):
                run.close_resources()
            self.assertEqual(tt.resolve_task_overrides(run.child_task_id), {})
            self.assertIsNone(tt.tool_session_cwd(run.child_task_id))
            self.assertNotIn(run.child_task_id, tt._active_environments)
            self.assertTrue(fake_env.cleaned)
        finally:
            tt._active_environments.pop(run.child_task_id, None)
            tt.clear_task_env_overrides(run.child_task_id)


class ExecuteCodeAndPathOverrideTest(_SandboxCase):
    """execute_code / workspace_paths 必须按 task override 识别 docker 轨道。"""

    def test_execute_code_uses_task_override_env_type(self):
        from unittest import mock
        from tools import terminal_tool as tt
        import tools.code_execution_tool as ce
        task_id = "child-code-1"
        tt.register_task_env_overrides(task_id, {"env_type": "docker", "cwd": "/workspace"})
        try:
            with mock.patch.object(tt, "_get_env_config", return_value={"env_type": "local", "timeout": 30}), \
                 mock.patch.object(tt, "_docker_has_host_access", return_value=False), \
                 mock.patch("approval.gate.check_execute_code_guard", return_value={"approved": True}) as guard, \
                 mock.patch("agent.deadline.run_bounded_sync",
                            return_value=SimpleNamespace(timed_out=False, value=False)), \
                 mock.patch("hermes_cli.observability.shared_metrics_loop.record_execution_backend",
                            side_effect=lambda _n, _k, value: value), \
                 mock.patch.object(ce, "_execute_remote", return_value="REMOTE") as remote, \
                 mock.patch.object(ce, "_load_config", return_value={"timeout": 30}):
                out = ce.execute_code("print(1)", task_id=task_id)
            self.assertEqual(out, "REMOTE")
            remote.assert_called_once()
            self.assertEqual(guard.call_args.args[1], "docker")
        finally:
            tt.clear_task_env_overrides(task_id)

    def test_workspace_paths_resolve_container_workspace_from_override(self):
        from unittest import mock
        from tools import terminal_tool as tt
        from terminal_backends import workspace_paths as wp
        task_id = "child-paths-1"
        tt.register_task_env_overrides(task_id, {"env_type": "docker", "cwd": "/workspace"})
        try:
            with mock.patch.object(tt, "_get_env_config", return_value={"env_type": "local", "cwd": "/root"}):
                with tt._env_lock:
                    tt._active_environments.pop(tt._resolve_container_task_id(task_id), None)
                self.assertEqual(wp._terminal_env_type_for_task(task_id), "docker")
                self.assertTrue(wp._uses_container_paths(task_id))
                self.assertEqual(str(wp._resolve_path_for_task("foo.txt", task_id)), "/workspace/foo.txt")
        finally:
            tt.clear_task_env_overrides(task_id)


class TerminalWrapSkipTest(_SandboxCase):
    """terminal_tool 不再对 SandboxDockerEnvironment 套 wrap_terminal_command（避免双重 docker exec）。"""

    def test_sandbox_docker_environment_skips_extra_wrap(self):
        from unittest import mock
        from agent import subagent_sandbox_docker as dk
        from tools import terminal_tool as tt
        with mock.patch.object(dk, "resolve", return_value={"docker": "/usr/bin/docker",
                                                            "container": "hermes-sandbox",
                                                            "workspace": WORKSPACE, "home": HOME,
                                                            "env_file": None}), \
             mock.patch.object(dk.SandboxDockerEnvironment, "init_session", return_value=None):
            env = dk.SandboxDockerEnvironment(cwd="/workspace", timeout=30, task_id="child-1")
        with mock.patch("agent.subagent_sandbox.wrap_terminal_command", side_effect=AssertionError("wrapped")):
            out = tt._subagent_sandbox_wrap(env, "pwd", "/workspace", None, host_local=False)
        self.assertEqual(out, "pwd")

    def test_other_environment_still_uses_wrap(self):
        from unittest import mock
        from tools import terminal_tool as tt
        with mock.patch("agent.subagent_sandbox.wrap_terminal_command", return_value="WRAPPED") as wrap:
            out = tt._subagent_sandbox_wrap(SimpleNamespace(), "pwd", "/root", None, host_local=False)
        self.assertEqual(out, "WRAPPED")
        wrap.assert_called_once_with("pwd", "/root", workdir=None)


if __name__ == "__main__":
    unittest.main()
