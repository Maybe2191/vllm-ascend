# SPDX-License-Identifier: Apache-2.0
"""0.34.0 integration contracts using actual methods and CPU dependency fixtures."""

import logging
import sys
import time
import unittest
from types import MethodType, ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import test_kv_qos_ascend_config_contract as config_fixture
from test_kv_qos_main_contract import BASE, ROOT, load, method
from test_kv_qos_runtime_lifecycle import function

STORE = BASE / "kv_pool/ascend_store"


class ReleaseContracts(unittest.TestCase):
    setUp = config_fixture.AscendQosConfigContract.setUp

    def test_weight_transfer_trainer_inherits_worker_options_and_rejects_mismatch(self):
        common = ROOT / "vllm_ascend/distributed/weight_transfer/hccl_common.py"
        create = function(common, "stateless_init_process_group", {})
        trainer = function(
            common,
            "trainer_init",
            {"stateless_init_process_group": create, "torch": NS(accelerator=NS(current_device_index=lambda: 0))},
        )
        pg = Mock()
        rendezvous = ModuleType("vllm.distributed.utils")
        rendezvous.StatelessProcessGroup = NS(create=Mock(return_value=pg))
        native = ModuleType("vllm_ascend.distributed.device_communicators.pyhccl")
        native.PyHcclCommunicator = Mock(return_value=NS(available=True, disabled=False))
        options = {"hccl_sdma_qos": 4, "qos_service_level": 4, "qos_traffic_class": 128}
        with (
            patch.dict(sys.modules, {rendezvous.__name__: rendezvous, native.__name__: native}),
            patch.object(self.config, "get_ascend_config", side_effect=RuntimeError("trainer has no AscendConfig")),
        ):
            for config in ({}, options):
                pg.all_gather_obj.return_value = [None, config, config]
                trainer(dict(master_address="host", master_port=1234, world_size=3))
                pg.all_gather_obj.assert_called_with(None)
                native.PyHcclCommunicator.assert_called_with(pg, device=0, qos_config=config)
                create("host", 1234, 1, 3, 1, qos_config=config)
                pg.all_gather_obj.assert_called_with(config)
                native.PyHcclCommunicator.assert_called_with(pg, device=1, qos_config=config)
            native.PyHcclCommunicator.reset_mock()
            pg.all_gather_obj.return_value = [None, {}, options]
            with self.assertRaisesRegex(ValueError, "differs across inference workers"):
                trainer(dict(master_address="host", master_port=1234, world_size=3))
            native.PyHcclCommunicator.assert_not_called()

    def test_native_weight_init_chooses_legacy_or_configured_hccl(self):
        init = method(
            ROOT / "vllm_ascend/distributed/device_communicators/pyhccl.py",
            "PyHcclCommunicator",
            "_init_hccl_comm",
            {"WEIGHT_TRANSFER_GROUP_NAME": "weight_transfer"},
        )
        library = Mock()
        comm = NS(hccl=library, world_size=2, rank=0, unique_id=object())
        init(comm)
        init(comm, {})
        library.hcclCommInitRank.assert_called_with(2, comm.unique_id, 0)
        self.assertEqual(library.hcclCommInitRank.call_count, 2)
        library.hcclCommInitRankWithQos.assert_not_called()
        options = {"hccl_sdma_qos": 4}
        init(comm, options)
        library.hcclCommInitRankWithQos.assert_called_once_with(2, comm.unique_id, 0, options, "weight_transfer")

    def test_typed_buffer_registration_and_host_rejection(self):
        buffers = load(STORE / "buffer.py", "_qos_v034_buffers")
        register = method(STORE / "backend/mooncake_backend.py", "MooncakeBackend", "register_buffer", vars(buffers))
        obj = NS(qos_pool=Mock())
        register(obj, [buffers.BufferDescriptor(address=4096, size_bytes=512)])
        obj.qos_pool.register_buffers.assert_called_once_with([4096], [512])
        with self.assertRaisesRegex(ValueError, "Host"):
            register(
                obj,
                [buffers.BufferDescriptor(address=8192, size_bytes=256, memory_location=buffers.MemoryLocation.HOST)],
            )
        self.assertEqual(obj.qos_pool.register_buffers.call_count, 1)

    def test_scheduler_keeps_finished_tail_priority_after_request_cleanup(self):
        class Metadata:
            def __init__(self, *args, **kwargs):
                self.requests = []

            def add_request(self, request):
                self.requests.append(request)

        build = method(
            STORE / "pool_scheduler.py",
            "BaseKVPoolScheduler",
            "build_connector_meta",
            {"AscendConnectorMetadata": Metadata},
        )
        policy = self.policy.KvQosPolicy.from_ascend_config(self.config.KvTransferQosConfig(request_priority=True))
        live = NS(req_id="live", kv_priority=None)
        tail = NS(req_id="finished", kv_priority=6, boundary_puts=[(0, 8, 128)])
        obj = NS(
            qos_policy=policy,
            kv_role="kv_producer",
            can_put=True,
            use_layerwise=False,
            load_specs={},
            _request_trackers={},
            _preempted_req_ids=set(),
            _async_loading_req_ids=set(),
            _unfinished_requests={
                "live": (NS(kv_transfer_params={"kv_priority": "medium"}), [[2]]),
                "finished": (NS(kv_transfer_params={"kv_priority": "high"}), [[8]]),
            },
            _finished_partial_tail_metas={"finished": tail},
            _process_new_request=lambda *args: live,
            _apply_current_save_block_ids=Mock(),
            retain_blocks_for_save=Mock(),
        )
        output = NS(
            finished_req_ids={"finished"},
            preempted_req_ids=set(),
            scheduled_new_reqs=[NS(req_id="live")],
            scheduled_cached_reqs=NS(req_ids=[]),
        )
        result = build(obj, output)
        self.assertEqual([(r.req_id, r.kv_priority) for r in result.requests], [("live", 4), ("finished", 6)])
        self.assertNotIn("finished", obj._unfinished_requests)
        self.assertEqual(tail.boundary_puts, [(0, 8, 128)])
        self.assertEqual(obj.retain_blocks_for_save.call_count, 2)

    def test_boundary_put_uses_request_lane_after_ready_event(self):
        events = []
        put = method(
            STORE / "kv_transfer.py",
            "KVCacheStoreSendingThread",
            "_store_boundary_puts",
            {"block_hash_to_str": lambda value: value},
        )
        backend = NS(put=Mock(), put_request=Mock(side_effect=lambda *args: events.append("put") or [True]))
        obj = NS(
            m_store=backend,
            token_database=NS(hash_block_size=128, _get_key_prefix=lambda _: "p-"),
            _get_block_size=lambda _: 128,
            _prepare_value=lambda *args, **kwargs: ([4096], [512], 1),
            _get_missing_indices=lambda keys: [0],
        )
        meta = NS(
            req_id="r",
            kv_priority=6,
            boundary_puts=[(0, 1, 128)],
            block_hashes=["hash"],
            current_event=NS(synchronize=lambda: events.append("ready")),
        )
        self.assertTrue(put(obj, meta))
        self.assertEqual(events, ["ready", "put"])
        backend.put_request.assert_called_once_with("r", 6, ["p-hash"], [[4096]], [[512]])
        backend.put.assert_not_called()

    def test_shutdown_joins_both_threads_before_pool_close_and_is_idempotent(self):
        events = []

        def thread(name):
            return NS(
                stop=lambda: events.append("stop_" + name),
                is_alive=lambda: True,
                join=lambda: events.append("join_" + name),
            )

        obj = NS(
            _closed=False,
            kv_send_thread=thread("send"),
            kv_recv_thread=thread("recv"),
            m_store=NS(close=lambda: events.append("close")),
        )
        stop = method(STORE / "pool_worker.py", "BaseKVPoolWorker", "_stop_transfer_threads", {})
        shutdown = method(STORE / "pool_worker.py", "BaseKVPoolWorker", "shutdown", {})
        obj._stop_transfer_threads = MethodType(stop, obj)
        shutdown(obj)
        shutdown(obj)
        self.assertEqual(events, ["stop_send", "stop_recv", "join_send", "join_recv", "close"])

    def test_lookup_timeout_preserves_resources_and_can_retry(self):
        close = method(STORE / "lookup_key.py", "LookupKeyServer", "close", {"_QOS_LOOKUP_SHUTDOWN_TIMEOUT_S": 60})
        obj = NS(_closed=False, running=True, pool_worker=NS(m_store=NS(qos_pool=object())), thread=Mock())
        obj.thread.is_alive.side_effect = [True, False]
        with self.assertRaisesRegex(TimeoutError, "lookup server did not stop"):
            close(obj)
        self.assertFalse(obj._closed)
        close(obj)
        close(obj)
        self.assertTrue(obj._closed)
        self.assertFalse(obj.running)
        self.assertEqual(obj.thread.join.call_count, 2)
        obj.thread.join.assert_called_with(timeout=60)

    def test_sync_zeroing_fence_is_retained(self):
        stream = Mock()
        fence = method(
            STORE / "pool_worker.py",
            "KVPoolWorker",
            "_wait_for_block_zeroing_before_get",
            {"torch": NS(npu=NS(current_stream=lambda: stream))},
        )
        fence(NS(load_async=False, kv_role="kv_producer"))
        fence(NS(load_async=True, kv_role="kv_producer"))
        stream.synchronize.assert_called_once()

    def test_sync_get_keeps_zeroing_order_and_per_block_failure_handling(self):
        namespace = {"logger": logging.getLogger(__name__), "time": time}
        function(STORE / "layerwise/kv_transfer.py", "_circular_shift", namespace)
        function(STORE / "kv_transfer.py", "record_failed_blocks", namespace)
        start_load = method(STORE / "pool_worker.py", "KVPoolWorker", "start_load_kv", namespace)
        for priority in (None, 6):
            for raises in (False, True):
                if priority is None and raises:
                    continue
                with self.subTest(priority=priority, raises=raises):
                    events = []

                    def get(*args, events=events, raises=raises):
                        events.append("get")
                        if raises:
                            raise RuntimeError("native transfer failed")
                        return [0, -5]

                    store = NS(get=Mock(side_effect=get), get_request=Mock(side_effect=get))
                    obj = NS(
                        group_uses_align_state=[False],
                        cache_transfer_granularity=128,
                        load_async=False,
                        tp_mismatch=False,
                        grouped_block_size=[128],
                        tp_rank=0,
                        backend_name="mooncake",
                        enable_partial_hash_hits=False,
                        m_store=store,
                        token_database=NS(
                            project_group_ids=lambda groups: groups,
                            load_mask=lambda *args: {},
                            process_token_key_strings_with_block_ids=lambda *args, **kwargs: [
                                (0, 128, "a", b"hash", 11),
                                (128, 256, "b", b"hash", 12),
                            ],
                            prepare_value=lambda *args, **kwargs: ([100], [8], kwargs["block_id"]),
                        ),
                        _wait_for_block_zeroing_before_get=lambda events=events: events.append("zeroing"),
                        _record_kv_connector_operation=Mock(),
                        _record_invalid_blocks_ids=Mock(),
                        _record_failed_request=Mock(),
                    )
                    request = NS(
                        req_id="r",
                        kv_priority=priority,
                        kv_cache_group_ids=[0],
                        token_len_chunk=256,
                        block_ids_by_group=[[11, 12]],
                        block_hashes=[b"hash"],
                        load_spec=NS(
                            can_load=True, kvpool_cached_tokens=256, vllm_cached_tokens=0, tail_key_boundaries=[]
                        ),
                    )
                    if raises:
                        with self.assertLogs(level="ERROR"):
                            start_load(obj, NS(requests=[request]))
                    else:
                        start_load(obj, NS(requests=[request]))
                    self.assertEqual(events, ["zeroing", "get"])
                    obj._record_invalid_blocks_ids.assert_called_once_with({11, 12} if raises else {12})
                    if priority is None:
                        store.get.assert_called_once()
                        store.get_request.assert_not_called()
                    else:
                        store.get_request.assert_called_once_with("r", 6, ["a", "b"], [[100], [100]], [[8], [8]])
                        store.get.assert_not_called()

    def test_collective_buffer_settings_and_qos_coexist(self):
        collective = self.config.CollectiveCommunicationQosConfig(enabled=True, manual={"tp": "high"})
        namespace = {
            "get_ascend_device_type": lambda: "A5",
            "AscendDeviceType": NS(A5="A5"),
            "get_ascend_config": lambda: NS(ai_qos=NS(collective_communication=collective)),
            "calculate_dp_buffer_size": lambda: 12,
            "get_default_buffer_config": lambda: {"hccl_buffer_size": 200},
            "SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME": "sleep",
            "SLEEP_LIFECYCLE_ANCHOR_BUFFER_SIZE": 1,
        }
        for name in ("normalize_hccl_group_name", "get_hccl_qos_config", "get_hccl_config_for_pg_options"):
            function(ROOT / "vllm_ascend/utils.py", name, namespace)
        options = namespace["get_hccl_config_for_pg_options"]
        self.assertEqual(
            options("tp"),
            {"hccl_buffer_size": 200, "hccl_sdma_qos": 6, "qos_service_level": 6, "qos_traffic_class": 192},
        )
        self.assertEqual(options("dp")["hccl_buffer_size"], 12)
        self.assertEqual(options("sleep")["hccl_buffer_size"], 1)
        self.assertNotIn("hccl_buffer_size", options("mc2"))
        namespace["get_ascend_device_type"] = lambda: "A3"
        self.assertIsNone(options("mc2"))
        self.assertEqual(options("tp"), {"hccl_buffer_size": 200})

    def test_default_world_and_netloader_preserve_existing_hccl_options(self):
        qos = {"hccl_sdma_qos": 4, "qos_service_level": 4, "qos_traffic_class": 128}
        namespace = {"get_hccl_qos_config": lambda name: qos, "_DEFAULT_WORLD_GROUP_NAME": "default_world"}
        merge = function(ROOT / "vllm_ascend/patch/worker/patch_distributed.py", "_merge_default_world_qos", namespace)
        options = NS(hccl_config={"hccl_buffer_size": 200, "group_name": "existing"})
        self.assertIs(merge(options), options)
        self.assertEqual(options.hccl_config, {"hccl_buffer_size": 200, "group_name": "existing", **qos})
        set_config = function(
            ROOT / "vllm_ascend/model_loader/netloader/executor/netloader_pg.py", "_set_hccl_config", namespace
        )
        set_config(options, "netloader")
        self.assertEqual(options.hccl_config, {"hccl_buffer_size": 200, "group_name": "netloader", **qos})
        namespace["get_hccl_qos_config"] = lambda name: {}
        untouched = NS(hccl_config={"hccl_buffer_size": 32})
        self.assertIs(merge(untouched), untouched)
        self.assertEqual(untouched.hccl_config, {"hccl_buffer_size": 32})


if __name__ == "__main__":
    unittest.main()
