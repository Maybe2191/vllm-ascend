# SPDX-License-Identifier: Apache-2.0
"""Validate the new KV label contract in vLLM's existing input validation step."""

import functools


def install_request_validation():
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.qos import get_request_qos_policy

    original = InputProcessor._validate_params
    if getattr(original, "_ascend_ai_qos_validated", False):
        return

    @functools.wraps(original)
    def validate(self, params, supported_tasks):
        if not hasattr(self, "_ascend_kv_qos_policy"):
            self._ascend_kv_qos_policy = get_request_qos_policy(self.vllm_config)
        policy = self._ascend_kv_qos_policy
        if policy is not None:
            extra = getattr(params, "extra_args", None) or {}
            request_params = extra.get("kv_transfer_params")
            try:
                policy.resolve_priority(request_params)
            except ValueError as exc:
                # AsyncLLM wraps raw ValueError as EngineGenerateError (HTTP
                # 500). Classify only request input failures as client errors;
                # policy construction and original processing stay unchanged.
                parameter = "kv_transfer_params"
                if isinstance(request_params, dict):
                    if "prefix_kv_load_priority" in request_params and "kv_priority" not in request_params:
                        parameter += ".prefix_kv_load_priority"
                    else:
                        parameter += ".kv_priority"
                raise VLLMValidationError(str(exc), parameter=parameter) from exc
        return original(self, params, supported_tasks)

    validate._ascend_ai_qos_validated = True  # type: ignore[attr-defined]
    InputProcessor._validate_params = validate
