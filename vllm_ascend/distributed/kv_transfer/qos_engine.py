# SPDX-License-Identifier: Apache-2.0
"""Initialize upstream Ascend engines under a shared, startup-only lock.

Both pools must use this adapter. Native construction and initialize() can read
the process environment, so the lock covers both, including configuration reads.
Requests never enter this scope. Unrelated native engine initialization must not
run concurrently with QoS pool construction in the same worker.
"""

import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from vllm_ascend import envs

# A single lock for PD and Store: separate per-pool locks cannot protect environ.
INIT_LOCK = RLock()
RESOURCE_CONFIG_KEY = "transports/ascend_direct/global_resource_config"


class TransferEngine(Protocol):
    def initialize(self, host: str, metadata: str, protocol: str, device: str) -> int: ...
    def get_rpc_port(self) -> int: ...
    def get_engine(self) -> Any: ...
    def register_memory(self, ptr: int, size: int) -> int: ...
    def unregister_memory(self, ptr: int) -> int: ...
    def batch_transfer_sync_read(
        self, session: str, local: Sequence[int], remote: Sequence[int], sizes: Sequence[int]
    ) -> int: ...
    def batch_transfer_sync_write(
        self, session: str, local: Sequence[int], remote: Sequence[int], sizes: Sequence[int]
    ) -> int: ...


@lru_cache(maxsize=1)
def _config_directory() -> tempfile.TemporaryDirectory[str]:
    # Retain snapshots for the worker lifetime, even if a caller retains an
    # engine beyond pool.close(). TemporaryDirectory removes them at normal
    # process exit. Only engine construction allocates a file, never a request.
    return tempfile.TemporaryDirectory(prefix="vllm-ascend-qos-")


def _load_tent_config(source: str | None) -> dict[str, Any]:
    if not source:
        return {}
    # Mooncake accepts a file path or an inline JSON object in MC_TENT_CONF.
    config = json.loads(source if source.lstrip().startswith("{") else Path(source).read_text())
    if not isinstance(config, dict):
        raise ValueError("TENT configuration must be an object")
    return config


def _apply_lane_resource(
    config: dict[str, Any],
    resource_env: str | None,
    overrides: Mapping[str, Any] | None,
    qos: int,
    *,
    for_store: bool,
) -> str:
    transports = config.setdefault("transports", {})
    if not isinstance(transports, dict):
        raise ValueError("TENT transports must be an object")
    direct = transports.setdefault("ascend_direct", {})
    if not isinstance(direct, dict):
        raise ValueError("TENT ascend_direct must be an object")
    # Match the native lookup: nested TENT string, flat TENT string, then
    # ASCEND_GLOBAL_RESOURCE_CONFIG. An empty TENT string falls back to env.
    flattened = config.pop(RESOURCE_CONFIG_KEY, None)
    raw_resource = direct.get("global_resource_config")
    if not isinstance(raw_resource, str):
        raw_resource = flattened if isinstance(flattened, str) else None
    resource = json.loads(raw_resource or resource_env or "{}")
    if not isinstance(resource, dict):
        raise ValueError("global resource config must be a JSON object")
    if "store" in resource:
        store_resource = resource.pop("store")
        if for_store:
            if not isinstance(store_resource, dict):
                raise ValueError("global resource config 'store' must be a JSON object")
            resource = store_resource
    # Existing deployments also use nested resource fields. Merge them into
    # the flat form so the lane has one unambiguous value for each field.
    if "comm_resource_config" in resource:
        legacy = resource.pop("comm_resource_config")
        if not isinstance(legacy, dict):
            raise ValueError("comm_resource_config must be a JSON object")
        for name, value in legacy.items():
            resource.setdefault(f"comm_resource_config.{name}", value)
    if overrides is not None:
        resource.update(overrides)
    if for_store:
        fabric_mem = direct.get("fabric_mem")
        if type(fabric_mem) is not bool:
            fabric_mem = config.get("transports/ascend_direct/fabric_mem")
        if fabric_mem is True or any(key == "fabric_memory" or key.startswith("fabric_memory.") for key in resource):
            raise ValueError("Store QoS lanes require direct memory transfer without fabric memory")
    resource["comm_resource_config.qos"] = qos
    serialized = json.dumps(resource, separators=(",", ":"))
    direct["global_resource_config"] = serialized
    return serialized


def initialize_engine(
    factory: Callable[[], TransferEngine],
    host: str,
    device_name: str,
    qos: int,
    resource_config: Mapping[str, Any] | None = None,
    *,
    for_store: bool = False,
) -> TransferEngine:
    """Create one lane using upstream initialize(host, metadata, protocol, device)."""
    if type(qos) is not int or not 0 <= qos <= 7:
        raise ValueError("QoS must be an integer in 0..7")
    resource_env = envs.MOONCAKE_ASCEND_RESOURCE_ENV
    tent_env = envs.MOONCAKE_TENT_CONFIG_ENV
    with INIT_LOCK:
        previous = {name: os.environ.get(name) for name in (resource_env, tent_env)}
        derived = _load_tent_config(previous[tent_env])
        resource = _apply_lane_resource(derived, previous[resource_env], resource_config, qos, for_store=for_store)
        fd, name = tempfile.mkstemp(prefix=f"tent-q{qos}-", suffix=".json", dir=_config_directory().name)
        with os.fdopen(fd, "w") as stream:
            json.dump(derived, stream)
        try:
            os.environ[resource_env] = resource
            os.environ[tent_env] = name
            engine = factory()
            rc = engine.initialize(host, "P2PHANDSHAKE", "ascend", device_name or "")
            if rc != 0:
                raise RuntimeError(f"QoS {qos}: upstream engine initialization failed: {rc}")
            return engine
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
