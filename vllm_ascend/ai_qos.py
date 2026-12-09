# SPDX-License-Identifier: Apache-2.0
"""Shared priority conversion; configuration lives in ascend_config.py."""

LEVEL_TO_QOS = {"low": 2, "medium": 4, "high": 6}
LEGACY_KV_PRIORITY_TO_QOS = {0: 2, 3: 4, 7: 6}
WEIGHT_TRANSFER_GROUP_NAME = "weight_transfer"


def normalize_kv_priority(value):
    """Normalize request labels and legacy integers to the 2/4/6 wire values."""
    if isinstance(value, str):
        name = value.strip().lower()
        if name in LEVEL_TO_QOS:
            return LEVEL_TO_QOS[name]
    if type(value) is int:
        if value in LEVEL_TO_QOS.values():
            return value
        if value in LEGACY_KV_PRIORITY_TO_QOS:
            return LEGACY_KV_PRIORITY_TO_QOS[value]
    raise ValueError("kv_priority must be low/medium/high or 2/4/6 (legacy 0/3/7 are accepted at ingress)")
