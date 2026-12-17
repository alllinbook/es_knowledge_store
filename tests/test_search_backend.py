"""不依赖 Nacos、数据库或模型服务的 OpenSearch 适配器测试。"""
import unittest
from unittest.mock import Mock, call, patch

import requests

from class_model import FilterModel, RequestParamModel
from search.base import SearchBackendError
from search.opensearch_backend import OpenSearchBackend
from search.query_builder import build_filter


def params(query="手机", **kwargs):
    return RequestParamModel(query=query, namespace="other", request_timestamp=1, **kwargs)


class OpenSearchBackendTests(unittest.TestCase):
    def setUp(self):
        self.post = self.enterContext(patch.object(requests, "post"))
        self.post.return_value.status_code = 200
        self.post.return_value.json.return_value = {"result": []}
        self.embed = Mock(return_value=([0.5], ([7, 9], [0.1, 0.2])))
        self.backend = OpenSearchBackend(
            table_name="goods", index_search_url="test-fetch", vector_search_url="test-multi",
            auth_header="test-only", embed=self.embed,
        )

    def test_fetch_only_uses_id_without_embedding_or_channel(self):
        self.backend.search_by_id("A", "web")
        self.embed.assert_not_called()
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args, ("test-fetch",))
        args = self.post.call_args.kwargs
        self.assertEqual(args["timeout"], 30)
        self.assertEqual(args["headers"]["Authorization"], "test-only")
        body = args["json"]
        self.assertEqual(set(body), {"tableName", "ids", "includeVector", "outputFields"})
        self.assertEqual(body["tableName"], "goods")
        self.assertEqual(body["ids"], ["A"])
        self.assertIs(body["includeVector"], False)
        self.assertEqual(len(body["outputFields"]), 22)

    def test_text_top_one_with_default_channel(self):
        self.backend.search_by_text("相机", "")
        self.embed.assert_called_once_with("相机")
        self.assertEqual(self.post.call_args.args, ("test-multi",))
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["topK"], 1)
        self.assertNotIn("filter", body)
        self.assertEqual(body["queries"], [{
            "indexName": "goods_message_str_vector",
            "vector": [0.5],
            "sparseData": {"count": [2], "indices": [7, 9], "values": [0.1, 0.2]},
            "namespace": "h5_zhifubao",
            "weight": 1,
        }])

    def test_hybrid_keeps_text_order_model_recall_and_filters(self):
        request = params(key_word="拍照", filter={
            "model_name": "Pro", "brand_name": ["甲", "乙"], "newness_degree": ["95新"],
            "type_name": ["手机"], "merchant_type": 2, "send_addr_city_name": "广州",
            "lease_term": [7, 30], "max_day_rent_amount": 5,
        })
        self.backend.hybrid_search(request, "web", 8)
        self.assertEqual(self.embed.call_args_list, [
            call("手机 拍照 Pro ['95新'] ['甲', '乙'] ['手机']"), call("Pro")
        ])
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["filter"], (
            "(brand_name='甲' OR brand_name='乙') AND newness_degree='95新' AND type_name='手机'"
            " AND contain(lease_term_vector,'7|30') AND merchant_type = '2'"
            " AND send_addr_city_name = '广州'"
        ))
        self.assertEqual([q["indexName"] for q in body["queries"]],
                         ["goods_message_str_vector", "model_name_vector"])
        for query in body["queries"]:
            self.assertEqual(query["namespace"], "web")
            self.assertEqual(query["weight"], 1.0)
        self.assertEqual((body["mode"], body["order"], body["topK"]), ("min", "DESC", 8))
        self.assertIs(body["includeVector"], False)
        self.assertEqual(body["proxima.hnsw.searcher.max_scan_ratio"], 1)

    def test_model_only_uses_one_query(self):
        self.backend.hybrid_search(params("", filter={"model_name": "Pro"}), "web", 10)
        self.embed.assert_called_once_with("Pro")
        queries = self.post.call_args.kwargs["json"]["queries"]
        self.assertEqual([q["indexName"] for q in queries], ["model_name_vector"])

    def test_rent_bounds_and_zero_values_keep_legacy_behavior(self):
        self.assertEqual(build_filter(FilterModel(
            min_day_rent_amount=5, max_day_rent_amount=20,
            min_total_rent_amount=50, max_total_rent_amount=100,
        )), (
            "highest_day_rent_amount >= 5.0 AND highest_day_rent_amount <= 20.0"
            " AND  total_amount_max >= 50.0 AND  total_amount_max <= 100.0"
        ))
        self.assertEqual(build_filter(FilterModel(merchant_type=0, min_day_rent_amount=0)), "")

    def test_upstream_status_and_detail_are_preserved(self):
        self.post.return_value.status_code = 429
        self.post.return_value.text = "limited"
        with self.assertRaises(SearchBackendError) as error:
            self.backend.search_by_text("相机", "web")
        self.assertEqual(error.exception.status_code, 429)
        self.assertEqual(error.exception.detail, "商品名搜索服务错误: limited")

    def test_connection_failure_and_embedding_timeout(self):
        self.post.side_effect = requests.ConnectionError("offline")
        with self.assertRaises(SearchBackendError) as error:
            self.backend.search_by_id("A", "web")
        self.assertEqual(error.exception.status_code, 502)
        self.assertEqual(error.exception.detail, "主键搜索连接失败: offline")
        self.embed.side_effect = requests.Timeout("timeout")
        with self.assertRaises(SearchBackendError) as error:
            self.backend.hybrid_search(params(), "web", 2)
        self.assertEqual(error.exception.status_code, 504)
        self.assertEqual(error.exception.detail, "向量搜索请求超时: timeout")
