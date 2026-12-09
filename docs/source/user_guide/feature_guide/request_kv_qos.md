# Request-level KV transfer priority

`additional_config.ai_qos` configures KV transfer priority independently of inference scheduling
priority. The initial backend is Mooncake; additional backend support can use
the same request-level interface.

## Configuration

Add this option to an existing KV transfer deployment:

```bash
--additional-config '{"ai_qos":{"kv_transfer":{"enabled":true,"request_priority":true,"default_priority":"low","log":false}}}'
```

If the deployment already uses `--additional-config`, add `ai_qos` to the same
JSON object. Python callers use `additional_config={"ai_qos": ...}`. The former
`--ai-qos` option has been removed; place its JSON value under the `ai_qos` key.

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` within an explicit `kv_transfer` section | Enable KV priority lanes. Omitting `ai_qos.kv_transfer` keeps existing behavior. |
| `request_priority` | `false` | Honor each request's `kv_priority` or TARS `prefix_kv_load_priority`. When disabled, use the configured default. |
| `default_priority` | `low` | Priority for requests without a priority, or all requests in fixed-priority mode. |
| `log` | `false` | Emit request-to-priority mapping logs; disabling logs does not disable QoS. |
| `resource_config` | `null` | Optional flat `comm_resource_config.*` overrides for inherited Mooncake settings. QoS is selected by the priority. |

Levels `low`, `medium`, and `high` map to channel QoS values `2`, `4`, and `6`.
Labels are case-insensitive; canonical numeric values `2`, `4`, and `6` are
also accepted. Legacy request labels `0`, `3`, and `7` are converted to `2`,
`4`, and `6` at ingress. Internal lane metadata uses only `2`, `4`, and `6`;
both PD peers must use the new mapping, so this is not mixed-version lane compatibility.

JSON parsing follows vLLM's standard `--additional-config` behavior.
`AscendConfig.ai_qos.kv_transfer` owns the typed defaults and startup validation,
alongside `AscendConfig.ai_qos.collective_communication`. Unknown fields, invalid
types and unsupported connector combinations fail during initialization.
Request labels are still checked for each request. Runtime components consume
the validated configuration without copying it into connector extra-config.

Legacy `kv_connector_extra_config.kv_qos` is rejected with a migration error:
move its default, request override, logging and resource options into
`ai_qos.kv_transfer`; arbitrary `priority_to_qos` maps are replaced by the three
fixed levels. The raw additional-config remains serializable for worker startup.

KV and collective QoS can be enabled together:

```json
{
  "ai_qos": {
    "kv_transfer": {
      "enabled": true,
      "request_priority": true,
      "default_priority": "low"
    },
    "collective_communication": {
      "enabled": true,
      "default_priority": "medium",
      "manual": {"tp": "high"}
    }
  }
}
```

Collective QoS retains its hardware/backend support restrictions. Matching
priority numbers alone do not establish identical arbitration across HIXL and HCCL.
For HCCL weight transfer, all inference workers must resolve the same
`weight_transfer` options. The trainer receives those options during TCP
rendezvous and can run without an inference configuration. Deploy this revision
on both the trainer and inference workers so they use the same rendezvous protocol.

For request-priority mode, add the following field to a Completion or Chat
Completion request:

```json
{"kv_transfer_params": {"kv_priority": "high"}}
```

TARS callers can send `prefix_kv_load_priority` with their existing values
`2`, `4`, or `6`. If both fields are present, they must resolve to the same
priority. The example proxies forward these fields to the receiving service,
and peer handoffs carry the resolved integer `kv_priority`. Invalid request
labels are rejected before scheduling. Fixed-priority mode uses the configured
default after checking consistency when both fields are present.

If an ordinary PD handoff lacks a canonical priority and needs a remote read,
that request follows the configured KV load failure policy. The worker still
notifies P to release the remote blocks.

## Supported transfer paths

| Connector | Data path |
| --- | --- |
| `AscendStoreConnector`, `backend=mooncake`, `use_layerwise=false` | Store GET/PUT |
| `MooncakeConnectorV1` | Decode-side PD READ |
| `MooncakeLayerwiseConnector` | Prefill-side layerwise PD WRITE |

Both peers must use compatible priority-lane implementations. The PD and Store
pools live in vLLM-Ascend and use upstream
`TransferEngine.initialize(host, "P2PHANDSHAKE", "ascend", device_name)`.
Mooncake must be built with TENT and `USE_ASCEND_DIRECT=ON`, using a matching
CANN/HIXL SDK.
No Mooncake Python pool modules or custom initialization binding are required.

During worker startup a shared lock serializes PD and Store engine construction
and initialization. Each lane receives its own `ASCEND_GLOBAL_RESOURCE_CONFIG`
and derived `MC_TENT_CONF` snapshot; original environment values are restored on
success and failure, and the original TENT file is never modified. Derived files
remain available for the worker lifetime. Initialize other native engines before
or after this scope, not concurrently in another thread. Requests only select
existing lanes; they do not mutate environment variables. Store lanes share the
original key space, and only the default lane contributes Store capacity.
The Store scheduler uses an RPC-only client for lookups.

Each lane inherits the effective Mooncake settings from the
`transports/ascend_direct/global_resource_config` entry in `MC_TENT_CONF`
when it supplies a value, or from `ASCEND_GLOBAL_RESOURCE_CONFIG`. In a
resource object with a `store` subtree, Store uses that subtree and PD uses the
top-level fields. The optional `ai_qos.kv_transfer.resource_config` overrides
individual inherited fields before the lane's QoS is set.

The A5 regression used a locally built Mooncake candidate based on
`07e658f0db89576fd95f6c610df53c20a0bc25cd` with CANN 9.1.0. Results apply to
that tested build and environment; other package builds require their own
compatibility validation.

The current Store path requires one KV cache group and equal Store TP sizes;
SSD offload and fabric-memory mode are rejected. Connector topology restrictions
still apply, including no decode-side PCP for ordinary PD. This option controls
KV transfers. Collective communication has its own sibling configuration;
operator submission options remain unsupported and are rejected.

Do not combine request-level QoS with explicit connector `qos_priority`.
That existing setting remains available when request-level QoS is disabled.
Channel tagging requires compatible device/network QoS configuration to affect
traffic arbitration; it does not change the inference scheduler's request order.

## Regression checks

The 0.34.0 backport retains typed device-buffer registration, block-zeroing
synchronization, partial-block save metadata, per-key transfer status and
worker shutdown ordering. Finished partial-block saves retain their priority
after request cleanup. Existing HCCL buffer sizing and sleep lifecycle settings
are preserved when collective QoS is added.

The original KV PR reported passing 39 supported A5 test groups before this
configuration refactor and the change to 2/4/6: native PD and Store pools,
Store cold restart, installed adaptation tests, disabled controls, fixed and
request priorities, sync/async Store loading, chunked prefill, async scheduling,
layerwise PD, and supported TP2/PP2/PCP2 configurations. Checks included actual
HTTP inference with dummy weights, transfer data and completion, channel QoS,
and generated-token consistency. These are functional checks, not pretrained
model accuracy or throughput measurements. They do not validate the combined
PR configuration or the new mapping; those require a new hardware regression.

The PCP2 Store cases enabled `save_decode_cache=true` to exercise suffix-cache
saving and readback. Ordinary PD with PCP2 on both peers remains excluded by
the pinned upstream decode-side topology restriction. Cross-host, TP4/TP8 and
DP>1 configurations are outside this validation scope.

The focused tests can run from the repository root with the supported vLLM
installation available:

```bash
python -m pytest -q --timeout=60 \
  tests/ut/distributed/kv_transfer/test_kv_qos_*.py \
  tests/ut/distributed/kv_transfer/kv_p2p/test_qos_pd.py \
  tests/ut/distributed/kv_transfer/kv_pool/ascend_store/test_qos.py \
  tests/ut/kv_offload/test_kv_qos_adaptation.py
```
