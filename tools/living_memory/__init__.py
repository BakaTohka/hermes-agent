"""十香的「活的记忆」引擎：会淡忘的分权重记忆，与隐式的情绪余韵。

- ``mood.py``：情绪余韵（P0）。一个小状态文件记录「现在的心情、原因、还会持续多久」，
  渲染给模型的永远是一行自然语言，不含任何数值。
- ``weighted_memory.py``：分权重记忆（P1）。经历 / 偏好 / 约定按半衰期衰减，被提起则加深；
  权重够低只归档、永不删除；每天生成一份常驻快照。
- ``bridge.py``：``memory`` 工具的适配层，把 ``target="decay"`` / ``"mood"`` 的操作翻译成
  上面两个引擎的调用。

数据目录默认是 ``<HERMES_HOME>/workspace/living_memory``，可用环境变量 ``LIVING_MEMORY_DIR`` 覆盖。
两个引擎也都能脱离工具、以 ``python3 -m tools.living_memory.<模块>`` 单独运行。
"""
