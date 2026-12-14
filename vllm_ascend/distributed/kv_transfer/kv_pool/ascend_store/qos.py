# SPDX-License-Identifier: Apache-2.0
"""Request KV priority policy. Labels are independent of scheduler priority."""

import copy
import logging
from dataclasses import dataclass
from typing import Any

from vllm_ascend.ai_qos import LEVEL_TO_QOS, normalize_kv_priority


@dataclass(frozen=True)
class KvQosPolicy:
    priority_to_qos: dict[int, int]
    default_priority: int
    resource_config: dict[str, Any] | None
    level_names: bool = False
    request_priority_enabled: bool = True
    log_enabled: bool = False

    @classmethod
    def from_ascend_config(cls, config):
        """Snapshot the already validated typed config for a worker lifetime."""
        if not config.enabled:
            return None
        return cls(
            {q: q for q in LEVEL_TO_QOS.values()},
            config.get_qos(),
            copy.deepcopy(config.resource_config),
            True,
            config.request_priority,
            config.log,
        )

    @classmethod
    def from_config(cls, config):
        """Construct an internal lane policy; deployment input uses AscendConfig."""
        if config is None:
            return None
        if not isinstance(config, dict) or set(config) - {
            "priority_to_qos",
            "default_priority",
            "resource_config",
            "level_names",
            "request_priority",
            "log",
        }:
            raise ValueError("invalid kv_qos configuration")
        source = config.get("priority_to_qos")
        if not isinstance(source, dict) or not source:
            raise ValueError("kv_qos.priority_to_qos must be a nonempty mapping")
        mapping = {}
        for key, qos in source.items():
            if not (type(key) is int or isinstance(key, str) and key.isdecimal()):
                raise ValueError("priority labels must be integers in 0..255")
            priority = int(key)
            if not 0 <= priority <= 255 or priority in mapping:
                raise ValueError("invalid or duplicate priority label")
            if type(qos) is not int or not 0 <= qos <= 7:
                raise ValueError("QoS must be an integer in 0..7")
            mapping[priority] = qos
        default = config.get("default_priority", 2 if config.get("level_names") is True else 0)
        if type(default) is not int or default not in mapping:
            raise ValueError("default_priority must be a configured integer label")
        base = config.get("resource_config")
        if base is not None and (not isinstance(base, dict) or "store" in base or "comm_resource_config" in base):
            raise ValueError("resource_config must use flat literal keys")
        flags = [config.get("level_names", False), config.get("request_priority", True), config.get("log", False)]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("level_names/request_priority/log must be booleans")
        if flags[0] and mapping != {q: q for q in LEVEL_TO_QOS.values()}:
            raise ValueError("named KV levels require identity mapping 2/4/6")
        return cls(mapping, default, base, *flags)

    def select(self, priority):
        if type(priority) is not int or priority not in self.priority_to_qos:
            raise ValueError(f"unmapped KV priority: {priority!r}")
        return self.priority_to_qos[priority]

    def _normalize_priority(self, priority: Any) -> int:
        if self.level_names:
            priority = normalize_kv_priority(priority)
        self.select(priority)
        return priority

    def resolve_priority(self, params):
        if params is not None and not isinstance(params, dict):
            raise ValueError("kv_transfer_params must be an object")
        params = params or {}
        if "kv_priority" in params and "prefix_kv_load_priority" in params:
            priority = self._normalize_priority(params["kv_priority"])
            if priority != self._normalize_priority(params["prefix_kv_load_priority"]):
                raise ValueError("kv_priority and prefix_kv_load_priority must specify the same priority")
            return priority if self.request_priority_enabled else self.default_priority
        if not self.request_priority_enabled:
            return self.default_priority
        supplied = params.get("kv_priority", params.get("prefix_kv_load_priority", self.default_priority))
        return self._normalize_priority(supplied)

    def resolve_handoff_priority(self, params: dict[str, Any]) -> int:
        """P/D peers must send the canonical integer, even in fixed-priority mode."""
        priority = params.get("kv_priority")
        self.select(priority)
        return priority if self.request_priority_enabled else self.default_priority

    def request_priority(self, request):
        params = request.kv_transfer_params
        priority = self.resolve_priority(params)
        qos = self.select(priority)
        if self.log_enabled:
            logging.getLogger(__name__).info(
                "KV_QOS_MAP request=%s supplied=%r priority=%d lane_qos=%d request_priority=%s",
                getattr(request, "request_id", "input-validation"),
                (params or {}).get("kv_priority", (params or {}).get("prefix_kv_load_priority", "omitted")),
                priority,
                qos,
                self.request_priority_enabled,
            )
        return priority


def copy_qos_flags(qos: int) -> int:
    """Encode a request tier into MemCache copy flags.

    bit16 marks an explicit tier. bits 17-19 hold 2, 4 or 6.
    """
    if qos not in (2, 4, 6):
        raise ValueError(f"request qos must be 2, 4 or 6, got {qos}")
    return (1 << 16) | (qos << 17)


def get_request_qos_policy(vllm_config=None):
    """Read the same typed config used by collective-communication QoS."""
    # Lazy import avoids loading the platform/config module when testing pools.
    from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config

    ascend_config = init_ascend_config(vllm_config) if vllm_config is not None else get_ascend_config()
    return KvQosPolicy.from_ascend_config(ascend_config.ai_qos.kv_transfer)
