# SPDX-License-Identifier: Apache-2.0
"""CPU regression for the real AscendConfig factory/schema boundary.

Only logging, hardware discovery, and unrelated hardware derivations are mocked.
init_ascend_config, QoS policy conversion and Pydantic schemas execute their
actual source. JSON input uses a minimal argparse fixture, not vLLM's CLI.
This is not an engine startup or A5 test.
Run directly with Python as well as through pytest.
"""

import argparse
import contextlib
import copy
import dataclasses
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[4]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class AscendQosConfigContract(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(sys.modules))
        for name in ("vllm", "vllm.utils", "vllm_ascend", "vllm_ascend.device"):
            module = ModuleType(name)
            module.__path__ = [str(ROOT / "vllm_ascend")] if name == "vllm_ascend" else []
            sys.modules[name] = module
        logger: Any = ModuleType("vllm.logger")
        logger.logger = MagicMock()
        sys.modules[logger.__name__] = logger
        # Runtime diagnostics are independent of QoS configuration routing.
        runtime: Any = ModuleType("vllm_ascend.observability.runtime_config")
        runtime.ADDITIONAL_CONFIG_STRIP_KEYS = frozenset()
        runtime.build_runtime_config_from_additional = lambda config: NS(
            path=None, hot_reload=False, runtime_config=None
        )
        sys.modules[runtime.__name__] = runtime
        math: Any = ModuleType("vllm.utils.math_utils")
        math.cdiv = lambda a, b: -(a // -b)
        sys.modules[math.__name__] = math
        hardware: Any = ModuleType("vllm_ascend.device.hardware_profile")
        hardware.DeviceAdaptorFamily = NS(STANDARD="standard", FP8_OPTIMIZED="fp8_optimized")
        hardware.HardwareCapability = NS(NPUGRAPH_EX="fixture")
        hardware.get_current_hardware_profile = lambda: NS(
            supports=lambda cap: False, device_adaptor_family=hardware.DeviceAdaptorFamily.STANDARD
        )
        sys.modules[hardware.__name__] = hardware
        device: Any = ModuleType("vllm_ascend.device.device_config")
        device.is_950 = lambda: False
        sys.modules[device.__name__] = device
        expert: Any = ModuleType("vllm_ascend.distributed.expert_transfer.expert_offload_config")
        expert.validate_expert_offload_config = lambda *args: None
        sys.modules[expert.__name__] = expert
        utils: Any = ModuleType("vllm_ascend.utils")
        utils.clear_enable_sp = lambda: None
        sys.modules[utils.__name__] = utils

        load("vllm_ascend.config_utils", ROOT / "vllm_ascend/config_utils.py")
        load("vllm_ascend.kv_trace.kv_trace_config", ROOT / "vllm_ascend/kv_trace/kv_trace_config.py")
        self.config = load("vllm_ascend.ascend_config", ROOT / "vllm_ascend/ascend_config.py")
        self.policy = load(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.qos",
            ROOT / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/qos.py",
        )
        request = load(
            "vllm_ascend.patch.platform.patch_ai_qos_request",
            ROOT / "vllm_ascend/patch/platform/patch_ai_qos_request.py",
        )
        self.stack.enter_context(patch.object(request, "install_request_validation"))
        self.derive = self.stack.enter_context(patch.object(self.config.AscendConfig, "derive_and_validate"))
        self.stack.enter_context(patch.object(self.config.FinegrainedTPConfig, "_validate_preconditions"))
        self.stack.enter_context(patch.object(self.config.XliteGraphConfig, "_validate_preconditions"))
        self.stack.enter_context(patch.object(self.config, "_is_ascend_config_initialized", return_value=False))
        # Test the normal strict schema, regardless of optional Omni installs.
        find_spec = importlib.util.find_spec
        self.stack.enter_context(
            patch.object(
                importlib.util,
                "find_spec",
                side_effect=lambda name: None if name == "vllm_omni" else find_spec(name),
            )
        )

    def config_for(self, additional, connector="AscendStoreConnector"):
        extra = {"backend": "mooncake"} if connector == "AscendStoreConnector" else {}
        return NS(
            additional_config=additional,
            kv_transfer_config=NS(kv_connector=connector, kv_connector_extra_config=extra),
        )

    def factory(self, config):
        original = copy.deepcopy(config.additional_config)
        result = self.config.init_ascend_config(config)
        self.assertEqual(config.additional_config, original)
        self.assertIsInstance(result.ai_qos, self.config.AiQosConfig)
        self.assertFalse(result.enable_cpu_binding)
        return result

    def test_json_and_python_config_reach_same_factory_and_policy(self):
        for connector in ("AscendStoreConnector", "MooncakeConnectorV1", "MooncakeLayerwiseConnector"):
            for name, qos in (("low", 2), ("medium", 4), ("high", 6)):
                for request_priority in (False, True):
                    with self.subTest(connector=connector, level=name, request_priority=request_priority):
                        additional = {
                            "enable_cpu_binding": False,
                            "ai_qos": {"kv_transfer": {"request_priority": request_priority, "default_priority": name}},
                        }
                        parser = argparse.ArgumentParser()
                        parser.add_argument("--additional-config", type=json.loads, default={})
                        args = parser.parse_args(["--additional-config", json.dumps(additional)])
                        config = self.config_for(args.additional_config, connector)
                        typed = self.factory(config)
                        python_config = self.config_for(copy.deepcopy(additional), connector)
                        self.factory(python_config)
                        self.assertEqual(config.additional_config, python_config.additional_config)
                        self.assertEqual(
                            config.kv_transfer_config.kv_connector_extra_config,
                            python_config.kv_transfer_config.kv_connector_extra_config,
                        )
                        policy = self.policy.KvQosPolicy.from_ascend_config(typed.ai_qos.kv_transfer)
                        self.assertEqual(policy.resolve_priority({}), qos)
                        self.assertEqual(
                            policy.resolve_priority({"kv_priority": "high"}), 6 if request_priority else qos
                        )
                        self.assertEqual(policy.select(qos), qos)

    def test_request_override_and_serialization_preserved(self):
        additional = {"enable_cpu_binding": False, "ai_qos": {"kv_transfer": {"request_priority": True}}}
        config = self.config_for(additional)
        self.factory(config)
        restored = self.config_for(json.loads(json.dumps(config.additional_config)))
        typed = self.factory(restored)
        policy = self.policy.KvQosPolicy.from_ascend_config(typed.ai_qos.kv_transfer)
        self.assertEqual(policy.resolve_priority({"kv_priority": "high"}), 6)
        self.assertEqual(policy.resolve_priority({}), 2)
        self.assertEqual(additional, restored.additional_config)

    def test_disabled_qos_does_not_create_policy(self):
        config = self.config_for({"enable_cpu_binding": False, "ai_qos": {"kv_transfer": {"enabled": False}}})
        self.factory(config)
        self.assertNotIn("kv_qos", config.kv_transfer_config.kv_connector_extra_config)

    def test_no_qos_config_remains_supported(self):
        config = self.config_for({"enable_cpu_binding": False})
        self.factory(config)
        self.assertNotIn("kv_qos", config.kv_transfer_config.kv_connector_extra_config)

    def test_unknown_ascend_key_still_rejected(self):
        config = self.config_for({"enable_cpu_binding": False, "ai_qoss": {}})
        with self.assertRaisesRegex(ValueError, "ai_qoss"):
            self.factory(config)
        self.derive.assert_not_called()

    def test_invalid_qos_still_rejected(self):
        invalid: dict[str, Any]
        for invalid in (
            {"kv_transfer": {"default_priority": "urgent"}},
            {"kv_transfer": {"request_priority": "true"}},
            {"kv_transfer": {"unknown": 1}},
            {"collective_communication": {"manual": {"tp": "urgent"}}},
        ):
            with self.subTest(config=invalid):
                config = self.config_for({"enable_cpu_binding": False, "ai_qos": invalid})
                with self.assertRaises(ValueError):
                    self.factory(config)
        self.derive.assert_not_called()

    def test_kv_and_collective_config_coexist(self):
        config = self.config_for(
            {
                "ai_qos": {
                    "kv_transfer": {"request_priority": True, "default_priority": "high"},
                    "collective_communication": {"enabled": True, "manual": {"tp": "low"}},
                },
                "enable_cpu_binding": False,
            }
        )
        typed = self.factory(config)
        self.assertEqual(typed.ai_qos.kv_transfer.get_qos(), 6)
        self.assertEqual(typed.ai_qos.collective_communication.get_qos("tp"), 2)
        self.assertEqual(typed.ai_qos.collective_communication.get_qos("dp"), 4)
        self.assertNotIn("kv_qos", config.kv_transfer_config.kv_connector_extra_config)

    def test_collective_only_needs_no_kv_connector(self):
        config = self.config_for(
            {"enable_cpu_binding": False, "ai_qos": {"collective_communication": {"enabled": True}}}
        )
        config.kv_transfer_config = None
        typed = self.factory(config)
        self.assertFalse(typed.ai_qos.kv_transfer.enabled)
        self.assertEqual(typed.ai_qos.collective_communication.get_qos("tp"), 4)

    def test_transfer_preconditions_and_legacy_config(self):
        for connector, extra in [
            ("OtherConnector", {}),
            ("AscendStoreConnector", {"backend": "memcache"}),
            ("AscendStoreConnector", {"use_layerwise": True}),
            ("MooncakeConnectorV1", {"qos_priority": 0}),
            ("MooncakeConnectorV1", {"kv_qos": {"priority_to_qos": {"0": 0}}}),
        ]:
            with self.subTest(connector=connector, extra=extra):
                config = self.config_for({"ai_qos": {"kv_transfer": {}}}, connector)
                config.kv_transfer_config.kv_connector_extra_config.update(extra)
                with self.assertRaises(ValueError):
                    self.factory(config)

    def test_resource_config_validation_and_serialization(self):
        for resource in [
            {"comm_resource_config": {}},
            {"store": {}},
            {"comm_resource_config.qos": 7},
            {"invalid": object()},
            {"invalid": float("nan")},
        ]:
            with self.subTest(resource=resource), self.assertRaises(ValueError):
                self.config.KvTransferQosConfig(resource_config=resource)
        typed = self.config.AiQosConfig(
            kv_transfer={"resource_config": {"comm_resource_config.protocol_desc": ["ub_ctp:device"]}}
        )
        restored = self.config.AiQosConfig(**json.loads(json.dumps(dataclasses.asdict(typed))))
        self.assertEqual(restored, typed)
        policy = self.policy.KvQosPolicy.from_ascend_config(typed.kv_transfer)
        self.assertEqual(policy.resource_config, typed.kv_transfer.resource_config)
        policy.resource_config["comm_resource_config.protocol_desc"].append("changed")
        self.assertNotEqual(policy.resource_config, typed.kv_transfer.resource_config)

    def test_typed_config_disabled_paths(self):
        self.assertFalse(self.config.AiQosConfig().kv_transfer.enabled)
        self.assertTrue(self.config.AiQosConfig(kv_transfer={}).kv_transfer.enabled)
        self.assertIsNone(self.policy.KvQosPolicy.from_ascend_config(self.config.KvTransferQosConfig(enabled=False)))


if __name__ == "__main__":
    unittest.main()
