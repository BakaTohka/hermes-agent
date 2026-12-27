"""宿主机显式 POSIX ACL 不被 Hermes 0700 收紧策略覆盖的回归测试。

纯 stdlib unittest，可直接 ``python3 tests/test_posix_acl_preserve.py`` 运行；需要
setfacl 工具（缺失时跳过）。``hermes_constants.apply_secure_dir_policy`` 与
``secure_parent_dir`` 原本无条件 chmod 0700，而 Linux 的 chmod 会把 ACL mask 重写成
组权限位，导致 ``setfacl -m u:hermes-sub:...`` 的授权被静默清零。
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if sys.path[0] != str(PROJECT_ROOT):
    sys.path.insert(0, str(PROJECT_ROOT))

import hermes_constants as hc


@unittest.skipUnless(shutil.which("setfacl") and shutil.which("getfacl"), "需要 acl 工具（setfacl/getfacl）")
class PosixAclPreserveTest(unittest.TestCase):
    def _grant(self, path: str) -> str:
        subprocess.run(["setfacl", "-m", "u:hermes-sub:rwx", path], check=True)
        return subprocess.run(["getfacl", "-p", path], capture_output=True, text=True, check=True).stdout

    def test_apply_secure_dir_policy_keeps_named_acl(self):
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(hc, "_container_or_chmod_skipped", return_value=False), \
             mock.patch.object(hc, "_resolve_hermes_uid_gid", return_value=(None, None)):
            d = os.path.join(td, "shared")
            os.mkdir(d)
            os.chmod(d, 0o700)
            self._grant(d)
            self.assertEqual(stat.S_IMODE(os.stat(d).st_mode), 0o770)

            hc.apply_secure_dir_policy(d, home=td)

            # mask 仍在：hermes-sub 的命名条目保持 effective rwx
            acl = subprocess.run(["getfacl", "-p", d], capture_output=True, text=True, check=True).stdout
            self.assertEqual(stat.S_IMODE(os.stat(d).st_mode), 0o770)
            self.assertIn("mask::rwx", acl)
            self.assertIn("user:hermes-sub:rwx", acl)

    def test_secure_parent_dir_keeps_named_acl(self):
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "shared")
            os.mkdir(d)
            os.chmod(d, 0o700)
            self._grant(d)
            f = Path(d) / "secret.json"
            f.write_text("{}")
            os.chmod(f, 0o600)

            hc.secure_parent_dir(f)

            self.assertEqual(stat.S_IMODE(os.stat(d).st_mode), 0o770)

    def test_plain_dir_is_still_tightened_to_0700(self):
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(hc, "_container_or_chmod_skipped", return_value=False), \
             mock.patch.object(hc, "_resolve_hermes_uid_gid", return_value=(None, None)):
            d = os.path.join(td, "plain")
            os.mkdir(d)
            os.chmod(d, 0o755)
            hc.apply_secure_dir_policy(d, home=td)
            self.assertEqual(stat.S_IMODE(os.stat(d).st_mode), 0o700)


if __name__ == "__main__":
    unittest.main()
