from typing import Any, Dict, List, Protocol, TypedDict

from class_model import RequestParamModel


class SearchHit(TypedDict):
    """统一使用业务商品编码和渠道，屏蔽引擎的物理主键。"""

    id: str
    namespace: str
    fields: Dict[str, Any]


class SearchResult(TypedDict):
    result: List[SearchHit]


class SearchBackend(Protocol):
    """返回按相关性排序的候选商品，字段转换和去重由业务层统一处理。"""

    def search_by_id(self, goods_code: str, channelno: str) -> SearchResult:
        ...

    def search_by_text(self, text: str, channelno: str) -> SearchResult:
        ...

    def hybrid_search(
        self, params: RequestParamModel, channelno: str, top_k: int
    ) -> SearchResult:
        ...


class SearchBackendError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
