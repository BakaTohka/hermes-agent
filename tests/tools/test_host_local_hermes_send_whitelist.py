"""host-local 主动消息发送白名单的轻量测试。

确认固定目标 ``hermes send`` 命令在带/不带 ``--no-mirror`` 时都被放行，
同时仍拒绝目标或参数被篡改的调用。
"""

from tools.terminal_tool import _host_local_hermes_control_plane_command


def test_allows_fixed_send_without_no_mirror():
    """原有不带 --no-mirror 的固定发送命令继续放行。"""
    assert _host_local_hermes_control_plane_command(
        '/root/.local/bin/hermes send --to telegram:5901703548 --quiet "hi"'
    )


def test_allows_fixed_send_with_no_mirror():
    """巡检提示词新增的 --no-mirror 固定发送命令必须放行。"""
    assert _host_local_hermes_control_plane_command(
        '/root/.local/bin/hermes send --no-mirror --to telegram:5901703548 --quiet "hi"'
    )


def test_rejects_altered_send_target_or_extra_args():
    """目标、参数或附加命令被篡改时必须继续拒绝。"""
    assert not _host_local_hermes_control_plane_command(
        '/root/.local/bin/hermes send --no-mirror --to telegram:123 --quiet "hi"'
    )
    assert not _host_local_hermes_control_plane_command(
        '/root/.local/bin/hermes send --no-mirror --to telegram:5901703548 --quiet "hi" extra'
    )
    assert not _host_local_hermes_control_plane_command(
        '/root/.local/bin/hermes send --no-mirror --to telegram:5901703548 --quiet "hi" && id'
    )
