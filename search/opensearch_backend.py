"""阿里云 OpenSearch 向量检索版 HTTP 适配器。"""
import logging
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Tuple

import requests

from class_model import RequestParamModel
from .base import SearchBackendError, SearchResult
from .query_builder import build_filter, build_query_text


logger = logging.getLogger(__name__)
Embed = Callable[[str], Tuple[List[float], Tuple[List[int], List[float]]]]
OUTPUT_FIELDS = (
    "goods_code", "product_title", "channelno", "merchant_type", "leasemoldcode",
    "is_relet", "relet_type", "category_all", "brand_name", "model_name",
    "send_addr_prov_name", "send_addr_city_name", "goods_label", "marketing_statement",
    "spu_img", "lowest_day_rent_amount", "highest_day_rent_amount", "newness_degree",
    "specifications", "lease_term", "lease_amount", "goods_message",
)


@contextmanager
def _request_errors(operation: str):
    """模型请求和检索请求沿用相同的超时及连接错误映射。"""
    try:
        yield
    except requests.exceptions.Timeout as exc:
        raise SearchBackendError(504, f"{operation}请求超时: {exc}") from exc
    except requests.exceptions.ConnectionError as exc:
        raise SearchBackendError(502, f"{operation}连接失败: {exc}") from exc
    except requests.exceptions.RequestException as exc:
        raise SearchBackendError(502, f"{operation}请求失败: {exc}") from exc


class OpenSearchBackend:
    def __init__(
        self, *, table_name: str, index_search_url: str, vector_search_url: str,
        auth_header: str, embed: Embed,
    ):
        self.table_name = table_name
        self.index_search_url = index_search_url
        self.vector_search_url = vector_search_url
        self.auth_header = auth_header
        self.embed = embed

    def _post(self, url: str, body: Dict[str, Any], operation: str) -> SearchResult:
        response = requests.post(
            url,
            headers={"Authorization": self.auth_header, "Content-Type": "application/json"},
            json=body,
            timeout=30,
        )
        if response.status_code != 200:
            raise SearchBackendError(response.status_code, f"{operation}服务错误: {response.text}")
        # HA3 的 result 已符合内部格式，由公共结果转换逻辑校验响应。
        return response.json()

    def _vector_query(self, index: str, text: str, channelno: str, weight: float) -> dict:
        vector, (indices, values) = self.embed(text)
        return {
            "indexName": index,
            "vector": vector,
            "sparseData": {"count": [len(indices)], "indices": indices, "values": values},
            "namespace": channelno or "h5_zhifubao",
            "weight": weight,
        }

    def _multi_query(
        self, queries: List[dict], top_k: int, operation: str, expression: str = ""
    ) -> SearchResult:
        body = {
            "tableName": self.table_name,
            "queries": queries,
            "mode": "min",
            "topK": top_k,
            "includeVector": False,
            "outputFields": list(OUTPUT_FIELDS),
            "proxima.hnsw.searcher.max_scan_ratio": 1,
            "order": "DESC",
        }
        if expression:
            body["filter"] = expression
            logger.info("添加过滤条件: %s", expression)
        return self._post(self.vector_search_url, body, operation)

    def search_by_id(self, goods_code: str, channelno: str) -> SearchResult:
        # 现有 HA3 fetch 只按主键查询，不附加渠道条件。
        body = {
            "tableName": self.table_name,
            "ids": [goods_code],
            "includeVector": False,
            "outputFields": list(OUTPUT_FIELDS),
        }
        with _request_errors("主键搜索"):
            return self._post(self.index_search_url, body, "主键搜索")

    def search_by_text(self, text: str, channelno: str) -> SearchResult:
        with _request_errors("商品名搜索"):
            query = self._vector_query("goods_message_str_vector", text, channelno, 1)
            return self._multi_query([query], 1, "商品名搜索")

    def hybrid_search(
        self, params: RequestParamModel, channelno: str, top_k: int
    ) -> SearchResult:
        with _request_errors("向量搜索"):
            queries = []
            if params.query:
                queries.append(self._vector_query(
                    "goods_message_str_vector", build_query_text(params), channelno, 1.0
                ))
            if params.filter and params.filter.model_name:
                queries.append(self._vector_query(
                    "model_name_vector", params.filter.model_name, channelno, 1.0
                ))
            return self._multi_query(queries, top_k, "向量搜索", build_filter(params.filter))
