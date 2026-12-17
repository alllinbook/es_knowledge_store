"""离线回归测试。导入应用前隔离 Nacos、数据库和向量服务。"""
import importlib
import json
import logging
import os
import sys
import unittest
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient


def hit(code, **fields):
    return {"id": code, "namespace": "web", "fields": fields}


class SearchRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stubs = {name: Mock() for name in (
            "nacos", "dbutils.pooled_db", "ai_search_open_platform",
            "ai_search_open_platform_sparse",
        )}
        stubs["nacos"].NacosClient.return_value.get_config.return_value = json.dumps({
            "mysql": {"port": 3306, "max_connections": 3, "min_cached": 0},
            "knowledge_store": {"table_name": "test"},
        })
        with patch.dict(sys.modules, stubs), patch.dict(os.environ, APP_ENV="test"), \
                patch.object(logging, "basicConfig"):
            for name in ("hybrid_search", "get_param_for_nacos", "log_gennerate"):
                sys.modules.pop(name, None)
            cls.service = importlib.import_module("hybrid_search")
            cls.config = sys.modules["get_param_for_nacos"]
            cls.logs = sys.modules["log_gennerate"]
        cls.addClassCleanup(cls.service.executor.shutdown)
        cls.addClassCleanup(cls.service._embedding_executor.shutdown)
        cls.client = TestClient(cls.service.app)
        cls.addClassCleanup(cls.client.close)

    def setUp(self):
        self.engine = self.service.search_engine
        self.post = self.enterContext(patch.object(requests, "post"))
        self.post.return_value.status_code = 200
        self.post.return_value.json.return_value = {"result": []}
        self.enterContext(patch.object(self.service, "get_dense_and_sparse_embeddings",
                                       return_value=([1.0], ([1], [0.5]))))
        self.save_log = self.enterContext(patch.object(self.logs, "_save_search_log_to_db"))
        self.enterContext(patch.object(self.service, "logger"))
        self.enterContext(patch.object(self.logs, "logger"))
        self.enterContext(patch.object(self.config, "_logger"))
        self.base = {"application": "test", "channelno": "web", "user_id": "test"}
        self.search = {
            **self.base, "return_top_k": 2,
            "request_param": {"query": "手机", "namespace": "web",
                              "request_timestamp": 1700000000000},
        }
        self.index = {**self.base, "id_query": "A", "request_timestamp": 1700000000000}

    def test_invalid_item_does_not_discard_its_neighbors(self):
        rows = [hit("A"), {"fields": None}, None, hit(["bad"]), hit("B")]
        results = self.engine._process_results({"result": rows})
        self.assertEqual([item.goods_code for item in results], ["A", "B"])

    def test_backend_default_and_explicit_selection(self):
        manager = self.config.config_manager
        self.assertEqual(manager.get_knowledge_store_config()["search_backend"], "opensearch")
        self.assertIsInstance(self.engine.backend, self.service.OpenSearchBackend)
        with patch.dict(manager.config["knowledge_store"], search_backend="OpenSearch"):
            engine = self.service.ProductionHybridSearch()
            self.assertIsInstance(engine.backend, self.service.OpenSearchBackend)
        with patch.dict(manager.config["knowledge_store"], search_backend="unknown"):
            with self.assertRaisesRegex(ValueError, "不支持的搜索引擎"):
                self.service.ProductionHybridSearch()

    def test_injected_backend_handles_all_routes_without_ha3(self):
        backend = Mock(spec=self.service.SearchBackend)
        backend.search_by_id.return_value = {"result": [hit("A")]}
        backend.search_by_text.return_value = {"result": [hit("B")]}
        backend.hybrid_search.return_value = {"result": [hit("B"), hit("B"), hit("A"), hit("C")]}
        engine = self.service.ProductionHybridSearch(backend=backend)
        text = {**self.index, "id_query": None, "text_query": " 手机 "}
        with patch.object(self.service, "search_engine", engine):
            by_id = self.client.post("/api/index_search", json=self.index)
            by_text = self.client.post("/api/index_search", json=text)
            hybrid = self.client.post("/api/search", json=self.search)
        self.post.assert_not_called()
        backend.search_by_id.assert_called_once_with("A", "web")
        backend.search_by_text.assert_called_once_with("手机", "web")
        self.assertEqual(backend.hybrid_search.call_args.args[1:], ("web", 2))
        for response, expected in ((by_id, ["A"]), (by_text, ["B"]), (hybrid, ["B", "A"])):
            self.assertEqual(response.status_code, 200)
            items = response.json()["response_param"]["result"]
            self.assertEqual([row["goods_code"] for row in items], expected)

    def test_arrays_keep_contents_within_existing_string_contract(self):
        values = [{"颜色": "黑色"}, {"容量": "256G"}]
        for value in (values, json.dumps(values), repr(values), []):
            with self.subTest(value=value):
                result = self.engine.map_search_result_to_response(
                    {"specifications": value, "goods_message": value}
                )
                for field in (result.specifications, result.goods_message):
                    self.assertIsInstance(field, str)
                    self.assertEqual(json.loads(field), [] if value == [] else values)

    def test_existing_object_and_null_formats(self):
        item = self.engine.map_search_result_to_response({
            "specifications": "{'color': 'red'}", "goods_message": "null",
        })
        self.assertEqual(item.specifications, {"color": "red"})
        self.assertEqual(item.goods_message, {})

    def test_failed_mapping_does_not_reserve_code(self):
        bad = {**hit("A"), "namespace": None}
        rows = [bad, hit("A", product_title="first"), hit("A", product_title="second")]
        results = self.engine._process_results({"result": rows})
        self.assertEqual([item.product_title for item in results], ["first"])

    def test_top_k_after_dedup_preserves_order_and_response_shape(self):
        self.post.return_value.json.return_value = {
            "result": [hit("B"), hit("B"), hit("A"), hit("C")]
        }
        response = self.client.post("/api/search", json=self.search)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.post.call_args.kwargs["json"]["topK"], 2)
        data = response.json()
        self.assertEqual(set(data), {*self.base, "request_param", "leasemoldcode", "response_param"})
        self.assertEqual(data["request_param"]["request_timestamp"], 1700000000000)
        params = data["response_param"]
        self.assertEqual(set(params), {"result", "response_timestamp"})
        self.assertEqual([item["goods_code"] for item in params["result"]], ["B", "A"])
        self.assertLess(params["response_timestamp"], 10**10)
        self.save_log.assert_called_once()
        record = self.save_log.call_args.args[0]
        self.assertEqual(record.status, "success")
        self.assertGreater(record.response_timestamp, 10**12)
        self.assertEqual(record.response_params["goods_codes"], ["B", "A"])

    def test_valid_empty_results_remain_successful(self):
        for url, body in (("/api/search", self.search), ("/api/index_search", self.index)):
            with self.subTest(url=url):
                response = self.client.post(url, json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["response_param"]["result"], [])

    def test_invalid_payload_and_all_bad_items_return_502(self):
        text = {**self.index, "id_query": None, "text_query": "手机"}
        for url, body in (("/api/search", self.search), ("/api/index_search", self.index),
                          ("/api/index_search", text)):
            for raw in (None, {}, [], {"result": None}, {"result": {}},
                        {"result": [{"fields": None}]}, {"result": [dict(hit("A"), namespace=None)]}):
                with self.subTest(url=url, raw=raw):
                    self.post.return_value.json.return_value = raw
                    response = self.client.post(url, json=body)
                    self.assertEqual(response.status_code, 502)
                    self.assertEqual(set(response.json()), {"detail"})

    def test_invalid_json_from_upstream_returns_502(self):
        upstream = requests.Response()
        upstream.status_code = 200
        upstream._content = b"not-json"
        self.post.return_value = upstream
        text = {**self.index, "id_query": None, "text_query": "phone"}
        for url, body in (("/api/search", self.search), ("/api/index_search", self.index),
                          ("/api/index_search", text)):
            with self.subTest(url=url):
                response = self.client.post(url, json=body)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(set(response.json()), {"detail"})

    def test_timeout_logs_once_in_ms_and_keeps_http_status(self):
        self.post.side_effect = requests.exceptions.Timeout("timeout")
        with patch.object(self.service, "time") as clock:
            clock.time.return_value = 1800000000
            clock.perf_counter.side_effect = [10.0, 10.125]
            response = self.client.post("/api/search", json=self.search)
        self.assertEqual(response.status_code, 504)
        self.save_log.assert_called_once()
        record = self.save_log.call_args.args[0]
        self.assertEqual(record.status, "failed")
        self.assertEqual(record.response_timestamp, 1800000000000)
        self.assertEqual(record.response_params["response_timestamp"], record.response_timestamp)
        self.assertEqual(record.latency_ms, 125)

    def test_logging_failure_preserves_search_failure(self):
        self.save_log.side_effect = RuntimeError("log unavailable")
        self.post.side_effect = requests.exceptions.Timeout("timeout")
        response = self.client.post("/api/search", json=self.search)
        self.assertEqual(response.status_code, 504)
        self.save_log.assert_called_once()

    def test_health_always_closes_acquired_resources(self):
        for failure in (None, "cursor", "execute", "close"):
            with self.subTest(failure=failure), patch.object(self.service, "get_mysql_connection") as get:
                connection = get.return_value
                cursor = connection.cursor.return_value
                if failure == "cursor":
                    connection.cursor.side_effect = RuntimeError("cursor")
                elif failure:
                    getattr(cursor, failure).side_effect = RuntimeError(failure)
                response = self.client.get("/health_check")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["status"], "degraded" if failure else "healthy")
                connection.close.assert_called_once()
                if failure != "cursor":
                    cursor.close.assert_called_once()

    def test_nacos_initialization_preserves_original_exception(self):
        failure = ConnectionError("unavailable")
        with patch.object(self.config.nacos, "NacosClient", side_effect=failure), \
                self.assertRaises(ConnectionError) as raised:
            self.config.NacosConfigManager("test", "test", "test")
        self.assertIs(raised.exception, failure)
