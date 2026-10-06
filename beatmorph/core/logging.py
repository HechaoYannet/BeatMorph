"""统一日志配置。

全项目通过 ``from beatmorph.core.logging import get_logger`` 获取 logger，
保证日志格式、级别、W&B 集成一致。禁止直接使用 ``logging.getLogger`` 或 ``print``
做诊断输出（生产路径）。
"""

from __future__ import annotations

import logging
import sys
from typing import Any

_CONFIGURED = False


def make_console_utf8_safe() -> None:
    """把进程的 stdout/stderr 切成 UTF-8，**别让字符编码成为失败源**。

    实测（`beatmorph-export-phira`，Windows 默认 GBK 控制台）：警告行里的 `⚠️` 让 `print`
    抛 `UnicodeEncodeError` —— 而它发生在**包已经写完**之后，于是导出其实成功、进程却带着
    退出码 1 结束，用户看到的是一段 traceback。诊断面（日志/CLI 摘要）里的字符集不该决定
    命令的成败；编码不了的字符降级成替换符即可。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # 已关闭 / 被重定向且不可重配的流
            continue


def setup_logging(level: str = "INFO", json_output: bool = False) -> None:
    """配置根日志。幂等；可在 Hydra 主函数或 CLI 入口调用一次。

    Args:
        level: 日志级别字符串。
        json_output: 若 True，输出结构化 JSON 日志（便于容器化/ELK 采集）。
    """
    global _CONFIGURED
    make_console_utf8_safe()
    if _CONFIGURED:
        return
    handler = logging.StreamHandler()
    if json_output:
        handler.setFormatter(_JsonFormatter())
    else:
        fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        handler.setFormatter(logging.Formatter(fmt))
    root = logging.getLogger("beatmorph")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


class _JsonFormatter(logging.Formatter):
    """极简 JSON 行格式器（生产环境）。"""

    def format(self, record: logging.LogRecord) -> str:
        import json

        payload: dict[str, Any] = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    """获取以 ``beatmorph.`` 为前缀的 logger。"""
    if not name.startswith("beatmorph"):
        name = f"beatmorph.{name}"
    return logging.getLogger(name)
