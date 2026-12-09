# SPDX-License-Identifier: Apache-2.0
"""Typed QoS config, request labels and handoff contracts; CPU only."""

import json
import sys
import unittest
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import test_kv_qos_ascend_config_contract as config_fixture

ROOT = config_fixture.ROOT
load = config_fixture.load


class LevelContractTests(unittest.TestCase):
    setUp = config_fixture.AscendQosConfigContract.setUp

    def policy_for(self, **kwargs):
        return self.policy.KvQosPolicy.from_ascend_config(
            self.config.KvTransferQosConfig(request_priority=True, **kwargs)
        )

    def test_levels_and_legacy_numbers_roundtrip_to_new_wire_values(self):
        policy = self.policy_for()
        for names, expected in [
            (("low", "LOW", " LoW ", 0, 2), 2),
            (("medium", "MEDIUM", 3, 4), 4),
            (("high", "HiGh", 7, 6), 6),
        ]:
            for name in names:
                with self.subTest(name=name):
                    actual = policy.request_priority(NS(kv_transfer_params={"kv_priority": name}))
                    self.assertEqual(actual, expected)
                    self.assertEqual(policy.select(actual), expected)
                    wire = json.loads(json.dumps({"kv_priority": actual}))
                    self.assertEqual(policy.request_priority(NS(kv_transfer_params=wire)), expected)

    def test_invalid_labels(self):
        policy = self.policy_for()
        for value in (None, True, 1, 5, 8, -1, 6.0, "6", "urgent", {}, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                policy.resolve_priority({"kv_priority": value})
        with self.assertRaisesRegex(ValueError, "identity mapping"):
            self.policy.KvQosPolicy.from_config({"priority_to_qos": {2: 6, 4: 4, 6: 2}, "level_names": True})

    def test_defaults_and_fixed_priority(self):
        self.assertEqual(self.policy_for().resolve_priority(None), 2)
        policy = self.policy.KvQosPolicy.from_ascend_config(
            self.config.KvTransferQosConfig(request_priority=False, default_priority="MEDIUM")
        )
        self.assertEqual(policy.resolve_priority({"kv_priority": "HIGH"}), 4)
        self.assertEqual(policy.resolve_priority({"kv_priority": "ignored"}), 4)
        with self.assertRaises(ValueError):
            policy.resolve_priority("invalid object")

    def test_tars_priority_alias_and_conflicts(self):
        policy = self.policy_for()
        for supplied, expected in ((2, 2), (4, 4), (6, 6), (3, 4)):
            with self.subTest(supplied=supplied):
                self.assertEqual(policy.resolve_priority({"prefix_kv_load_priority": supplied}), expected)
        self.assertEqual(policy.resolve_priority({"kv_priority": "medium", "prefix_kv_load_priority": 4}), 4)
        with self.assertRaisesRegex(ValueError, "must specify the same priority"):
            policy.resolve_priority({"kv_priority": "high", "prefix_kv_load_priority": 4})
        fixed = self.policy.KvQosPolicy.from_ascend_config(self.config.KvTransferQosConfig())
        self.assertEqual(fixed.resolve_priority({"prefix_kv_load_priority": 4}), 2)
        with self.assertRaisesRegex(ValueError, "must specify the same priority"):
            fixed.resolve_priority({"kv_priority": "high", "prefix_kv_load_priority": 4})

    def test_typed_layerwise_policy_uses_canonical_peer_values(self):
        layer = load("_qos_layerwise_levels", ROOT / "vllm_ascend/distributed/kv_transfer/kv_p2p/layerwise_qos.py")
        for policy, expected in (
            (self.policy_for(), 4),
            (self.policy.KvQosPolicy.from_ascend_config(self.config.KvTransferQosConfig()), 2),
        ):
            layer.validate_policy(policy)
            supplied = {"do_remote_prefill": True, "prefix_kv_load_priority": 4}
            decode = NS(kv_transfer_params=supplied)
            layer.bind_request(policy, decode)
            layer.bind_request(policy, decode)
            self.assertEqual(
                decode.kv_transfer_params, dict(do_remote_prefill=True, kv_priority=expected, layerwise_qos_version=1)
            )
            self.assertIn("prefix_kv_load_priority", supplied)
            prefill = NS(
                kv_transfer_params=dict(
                    do_remote_decode=True, kv_priority=decode.kv_transfer_params["kv_priority"], layerwise_qos_version=1
                )
            )
            layer.bind_request(policy, prefill)
            self.assertEqual(prefill.kv_transfer_params["kv_priority"], expected)

    def test_logs_report_actual_lane(self):
        policy = self.policy_for(log=True)
        with self.assertLogs(policy.__class__.__module__, level="INFO") as recorded:
            policy.request_priority(NS(request_id="r", kv_transfer_params={"kv_priority": "HiGh"}))
        self.assertIn("priority=6 lane_qos=6", recorded.output[0])
        policy = self.policy_for()
        with self.assertNoLogs(policy.__class__.__module__, level="INFO"):
            policy.request_priority(NS(kv_transfer_params={"kv_priority": "high"}))

    def test_runtime_reader_uses_typed_config(self):
        typed = self.config.AiQosConfig(kv_transfer={"default_priority": "high"})
        with patch.object(self.config, "get_ascend_config", return_value=NS(ai_qos=typed)):
            self.assertEqual(self.policy.get_request_qos_policy().default_priority, 6)
        marker = object()
        with patch.object(self.config, "init_ascend_config", return_value=NS(ai_qos=typed)) as init:
            self.assertEqual(self.policy.get_request_qos_policy(marker).default_priority, 6)
            init.assert_called_once_with(marker)

    def test_request_hook_validates_before_original_and_is_idempotent(self):
        # Explicit exception fixture: tests hook classification, not upstream HTTP serialization.
        class ClientError(Exception):
            def __init__(self, message, *, parameter):
                super().__init__(message)
                self.parameter = parameter

        exceptions = ModuleType("vllm.exceptions")
        exceptions.VLLMValidationError = ClientError
        sys.modules[exceptions.__name__] = exceptions
        seen = []

        class Input:
            vllm_config = object()

            def _validate_params(self, params, supported_tasks):
                seen.append(params)
                return "original"

        module = ModuleType("vllm.v1.engine.input_processor")
        module.InputProcessor = Input
        sys.modules[module.__name__] = module
        # Reload to bypass the startup-install mock used by the factory fixture.
        hook = load("_qos_request_hook_test", ROOT / "vllm_ascend/patch/platform/patch_ai_qos_request.py")
        with patch.object(self.policy, "get_request_qos_policy", return_value=self.policy_for()) as read_policy:
            hook.install_request_validation()
            wrapped = Input._validate_params
            hook.install_request_validation()
            self.assertIs(wrapped, Input._validate_params)
            instance = Input()
            good = NS(extra_args={"kv_transfer_params": {"kv_priority": "HIGH"}})
            self.assertEqual(instance._validate_params(good, ("generate",)), "original")
            self.assertEqual(good.extra_args["kv_transfer_params"]["kv_priority"], "HIGH")
            for value in ({"kv_priority": True}, "invalid object"):
                with self.assertRaises(ClientError):
                    instance._validate_params(NS(extra_args={"kv_transfer_params": value}), ("generate",))
            read_policy.assert_called_once_with(instance.vllm_config)
        self.assertEqual(seen, [good])


if __name__ == "__main__":
    unittest.main()
