import time
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from starlette.concurrency import run_in_threadpool
import uvicorn

from ai_search_open_platform import text_to_embedding
from ai_search_open_platform_sparse import text_to_sparse
from get_param_for_nacos import config_manager, env
from dbutils.pooled_db import PooledDB
import pymysql
from pymysql import cursors
from class_model import (SearchRequest,
                         ResponseParamModel,
                         SearchResponse,
                         HealthResponse,
                         ServiceInfoResponse,
                         IndexSearchRequest, IndexSearchResponse)
from concurrent.futures import ThreadPoolExecutor as _EmbeddingExecutor
from search.base import SearchBackend, SearchBackendError
from search.opensearch_backend import OpenSearchBackend
from search.result_mapper import map_search_result_to_response, process_results

# 创建线程池用于执行数据库操作（注意：log_gennerate.py 跨模块引用此变量，不可删除）
executor = ThreadPoolExecutor(max_workers=10)

# 专用线程池用于并发调用 embedding 接口（每次2个任务）
_embedding_executor = _EmbeddingExecutor(max_workers=4)


def get_dense_and_sparse_embeddings(text: str):
    """
    并发调用 text_to_embedding（稠密向量）和 text_to_sparse（稀疏向量）
    返回 (dense_embedding, (sparse_indices, sparse_values))
    """
    future_dense = _embedding_executor.submit(text_to_embedding, text)
    future_sparse = _embedding_executor.submit(text_to_sparse, text)
    # 等待两个请求都完成
    dense_result = future_dense.result()
    sparse_result = future_sparse.result()
    return dense_result, sparse_result




# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(filename)s-%(name)s-L%(lineno)d | %(message)s'
)
logger = logging.getLogger(__name__)

# Mysql 连接池配置
MYSQL_POOL = PooledDB(
    creator=pymysql,
    **config_manager.get_mysql_config(),
    **config_manager.get_mysql_poll_config(),
    cursorclass=cursors.DictCursor
)

from log_gennerate import log_search_async


def get_mysql_connection():
    """获取MySQL连接"""
    return MYSQL_POOL.connection()


@contextmanager
def _search_errors(operation: str):
    """将适配层异常转换成原有 HTTP 状态码和错误详情。"""
    try:
        yield
    except HTTPException:
        raise
    except SearchBackendError as exc:
        logger.error("%s失败: %s", operation, exc.detail)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception as exc:
        logger.exception("%s失败", operation)
        raise HTTPException(status_code=500, detail=f"{operation}失败: {exc}") from exc


class ProductionHybridSearch:
    """编排业务查询、商品转换和响应封装，默认使用 OpenSearch。"""

    # 保留已有调用入口，两个查询接口共用同一套转换逻辑。
    map_search_result_to_response = staticmethod(map_search_result_to_response)
    _process_results = staticmethod(process_results)

    def __init__(self, backend: Optional[SearchBackend] = None):
        self.top_k = 10
        self.backend = backend if backend is not None else self._create_backend()

    def _create_backend(self) -> SearchBackend:
        config = config_manager.get_knowledge_store_config()
        name = (config.get("search_backend") or "opensearch").strip().lower()
        if name != "opensearch":
            raise ValueError(f"不支持的搜索引擎: {name}")

        self.vector_search_url = "http://ha-cn-q9w4i0lth01.public.ha.aliyuncs.com/vector-service/multi-query"
        self.index_search_url = "http://ha-cn-q9w4i0lth01.public.ha.aliyuncs.com/vector-service/fetch"
        self.auth_header = "Basic YXpqX2JpZ2RhdGE6ZkkzXmNGMCpsSjEhbw=="

        return OpenSearchBackend(
            table_name=config.get("table_name"),
            index_search_url=self.index_search_url,
            vector_search_url=self.vector_search_url,
            auth_header=self.auth_header,
            embed=lambda text: get_dense_and_sparse_embeddings(text),
        )

    def index_search(self, request_data: IndexSearchRequest) -> IndexSearchResponse:
        request_data.id_query = (request_data.id_query or "").strip() or None
        request_data.text_query = (request_data.text_query or "").strip() or None
        if bool(request_data.id_query) == bool(request_data.text_query):
            raise HTTPException(status_code=400, detail="id_query 和 text_query 必须且只能提供一个非空值")

        operation = "主键搜索" if request_data.id_query else "商品名搜索"
        with _search_errors(operation):
            if request_data.id_query:
                raw = self.backend.search_by_id(request_data.id_query, request_data.channelno)
            else:
                raw = self.backend.search_by_text(request_data.text_query, request_data.channelno)
            results = self._process_results(raw)
            logger.info("%s完成，返回 %d 条结果", operation, len(results))
            return IndexSearchResponse(
                application=request_data.application,
                user_id=request_data.user_id,
                request_param=request_data.id_query or request_data.text_query,
                response_param=ResponseParamModel(
                    result=results, response_timestamp=int(time.time())
                ),
            )

    def hybrid_search(self, request_data: SearchRequest) -> SearchResponse:
        with _search_errors("混合搜索"):
            top_k = request_data.return_top_k or self.top_k
            raw = self.backend.hybrid_search(
                request_data.request_param, request_data.channelno, top_k
            )
            results = self._process_results(raw)[:top_k]
            logger.info("混合搜索完成，返回 %d 条结果", len(results))
            return SearchResponse(
                application=request_data.application,
                user_id=request_data.user_id,
                channelno=request_data.channelno,
                request_param=request_data.request_param,
                leasemoldcode=request_data.leasemoldcode,
                response_param=ResponseParamModel(
                    result=results, response_timestamp=int(time.time())
                ),
            )


# 创建FastAPI应用和搜索实例
app = FastAPI(
    title="混合搜索服务",
    description="基于FastAPI的混合搜索服务，支持向量召回、关键词模糊匹配和精确过滤",
    version="1.0.0"
)

search_engine = ProductionHybridSearch()

@app.post("/api/index_search", response_model=IndexSearchResponse, summary="主键搜索",
          description="按照goods_code精确返回商品信息")
async def index_search(request_data: IndexSearchRequest):
    """
    主键查询接口
    :param request_data:
    :return:
    """
    start_time = time.time()
    logger.info(f"主键搜索当前请求入参：{request_data.model_dump_json()}")

    try:
        response_data = search_engine.index_search(request_data)

        logger.info(f"接口响应数据: {response_data.model_dump()}")

        # 计算并记录总耗时
        total_time_ms = (time.time() - start_time) * 1000
        logger.info(f"搜索完成: user_id={request_data.user_id}, "
                    f"耗时={total_time_ms:.2f}ms")


        return response_data

    except HTTPException:
        # 业务异常（如参数非法）原样抛出，由FastAPI返回结构化错误响应
        raise
    except Exception as e:
        # 记录错误并返回500，避免吞异常后返回None导致ResponseValidationError
        error_message = str(e)
        logger.error(f"搜索失败: user_id={request_data.user_id}, 错误: {error_message}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"主键搜索失败: {error_message}")


@app.post("/api/search", response_model=SearchResponse, summary="混合搜索",
          description="执行混合搜索，支持向量召回、关键词模糊匹配和精确过滤")
async def search_endpoint(request_data: SearchRequest, background_tasks: BackgroundTasks):
    """
    搜索接口，支持异步后台存储日志
    """
    start_time = time.perf_counter()
    request_timestamp = request_data.request_param.request_timestamp
    response_data = None
    error_message = None
    status = "success"

    try:
        # 记录请求开始
        logger.info(f"当前请求入参：{request_data.model_dump_json()}")
        # logger.info(f"接收搜索请求: application={request_data.application}, user_id={request_data.user_id}")
        # 简化的词表逻辑
        if request_data.request_param.query and "安卓" in request_data.request_param.query:
            logger.info("触发搜索系统的简化词表模块")
            logger.info(f"检测到查询中包含'安卓'，添加安卓手机品牌过滤")
            android_brands = ["华为", "小米", "OPPO", "vivo", "三星", "一加", "realme", "魅族", "中兴"]
            request_data.request_param.query += ",".join(str(item) for item in android_brands)

        # 同步检索包含阻塞 I/O，放入线程池执行，避免占用事件循环
        response_data = await run_in_threadpool(search_engine.hybrid_search, request_data)

        logger.info(f"接口响应数据: {response_data.model_dump()}")

        # 计算响应时间戳
        response_timestamp = int(time.time() * 1000)
        total_time_ms = (time.perf_counter() - start_time) * 1000

        # 准备请求参数日志数据
        request_params = {
            "application": request_data.application,
            "user_id": request_data.user_id,
            "channelno": request_data.channelno,
            "leasemoldcode": request_data.leasemoldcode,
            "return_top_k": request_data.return_top_k,
            "request_param": {
                "query": request_data.request_param.query,
                "key_word": request_data.request_param.key_word,
                "namespace": request_data.request_param.namespace,
                "filter": request_data.request_param.filter.dict() if request_data.request_param.filter else None,
                "request_timestamp": request_data.request_param.request_timestamp
            }
        }

        # 准备响应参数日志数据 - 只存储goods_code列表，不存储完整结果
        if response_data and response_data.response_param and response_data.response_param.result:
            # 提取所有商品的goods_code
            goods_codes = [item.goods_code for item in response_data.response_param.result]

            response_params = {
                "response_timestamp": response_timestamp,
                "result_count": len(response_data.response_param.result),
                "goods_codes": goods_codes,  # 存储goods_code列表
                "sample_goods_codes": goods_codes[:3] if len(goods_codes) > 3 else goods_codes  # 存储前3个作为示例
            }
            result_count = len(response_data.response_param.result)
        else:
            response_params = {
                "response_timestamp": response_timestamp,
                "result_count": 0,
                "goods_codes": [],
                "sample_goods_codes": []
            }
            result_count = 0

        # 添加后台任务存储日志（不阻塞当前请求）
        background_tasks.add_task(
            log_search_async,
            application=request_data.application,
            user_id=request_data.user_id,
            channelno=request_data.channelno,
            query=request_data.request_param.query,
            key_word=request_data.request_param.key_word,
            namespace=request_data.request_param.namespace,
            request_params=request_params,
            response_params=response_params,
            request_timestamp=request_timestamp,
            response_timestamp=response_timestamp,
            latency_ms=round(total_time_ms),
            status="success",
            error_message=None,
            result_count=result_count
        )

        # 计算并记录总耗时
        logger.info(f"搜索完成: user_id={request_data.user_id}, "
                    f"结果数量={result_count}, "
                    f"耗时={total_time_ms:.2f}ms")

        return response_data

    except Exception as e:
        # 计算响应时间戳
        response_timestamp = int(time.time() * 1000)
        total_time_ms = (time.perf_counter() - start_time) * 1000

        # 记录错误（HTTPException 的 str() 为空串，需取 detail 保留错误详情）
        error_message = getattr(e, 'detail', str(e))
        status = "failed"
        logger.error(f"搜索失败: user_id={request_data.user_id}, 错误: {error_message}", exc_info=True)

        # 准备日志数据（错误情况）
        request_params = {
            "application": request_data.application,
            "user_id": request_data.user_id,
            "channelno": request_data.channelno,
            "leasemoldcode": request_data.leasemoldcode,
            "return_top_k": request_data.return_top_k,
            "request_param": {
                "query": request_data.request_param.query,
                "key_word": request_data.request_param.key_word,
                "namespace": request_data.request_param.namespace,
                "filter": request_data.request_param.filter.dict() if request_data.request_param.filter else None,
                "request_timestamp": request_data.request_param.request_timestamp
            }
        }

        response_params = {
            "response_timestamp": response_timestamp,
            "error": error_message,
            "result_count": 0,
            "goods_codes": []
        }

        # 抛出 HTTPException 后 FastAPI 不会执行原响应的后台任务。
        await log_search_async(
            application=request_data.application,
            user_id=request_data.user_id,
            channelno=request_data.channelno,
            query=request_data.request_param.query,
            key_word=request_data.request_param.key_word,
            namespace=request_data.request_param.namespace,
            request_params=request_params,
            response_params=response_params,
            request_timestamp=request_timestamp,
            response_timestamp=response_timestamp,
            latency_ms=round(total_time_ms),
            status="failed",
            error_message=error_message,
            result_count=0
        )

        if isinstance(e, HTTPException):
            raise

        # 抛出HTTP异常
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")


@app.get("/api/search/logs/{user_id}", summary="查询用户搜索日志", description="查询指定用户的搜索日志")
async def get_user_search_logs(user_id: str, limit: int = 10, offset: int = 0):
    """
    查询用户的搜索日志（用于调试和分析）
    """
    connection = None
    cursor = None
    try:
        connection = get_mysql_connection()
        cursor = connection.cursor()

        # 查询日志总数
        count_sql = "SELECT COUNT(*) as total FROM search_logs WHERE user_id = %s"
        cursor.execute(count_sql, (user_id,))
        total = cursor.fetchone()['total']

        # 查询日志详情，使用JSON_EXTRACT解析JSON字段
        query_sql = """
        SELECT 
            log_id, request_id, application, channelno, query, key_word,
            request_timestamp, response_timestamp, latency_ms, status,
            result_count, created_time,
            JSON_EXTRACT(request_params, '$.request_param.query') as search_query,
            JSON_EXTRACT(request_params, '$.request_param.filter') as filter_condition,
            JSON_EXTRACT(request_params, '$.request_param.leasemoldcode') as leasemoldcode,
            JSON_EXTRACT(response_params, '$.result_count') as log_result_count,
            JSON_EXTRACT(response_params, '$.goods_codes') as goods_codes,
            JSON_EXTRACT(response_params, '$.sample_goods_codes') as sample_goods_codes
        FROM search_logs 
        WHERE user_id = %s 
        ORDER BY request_timestamp DESC 
        LIMIT %s OFFSET %s
        """
        cursor.execute(query_sql, (user_id, limit, offset))
        logs = cursor.fetchall()

        return {
            "user_id": user_id,
            "total": total,
            "logs": logs,
            "limit": limit,
            "offset": offset
        }

    except Exception as e:
        logger.error(f"查询用户搜索日志失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"查询日志失败: {str(e)}")
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


@app.get("/api/search/info", response_model=ServiceInfoResponse, summary="服务信息", description="获取搜索服务信息")
async def search_info():
    """搜索服务信息接口"""
    return ServiceInfoResponse(
        service="hybrid-search",
        version="1.0.0",
        features={
            "vector_search": True,
            "keyword_fuzzy_match": True,
            "exact_filter": True,
            "auto_deduplication": True,
            "async_logging": True,
            "log_goods_codes": True  # 新增特性：日志中存储goods_code
        },
        timestamp=time.time()
    )


@app.get("/health_check", response_model=HealthResponse, summary="健康检查", description="服务健康检查")
async def health_check():
    """健康检查接口"""
    try:
        # 检查数据库连接
        with closing(get_mysql_connection()) as connection:
            with closing(connection.cursor()) as cursor:
                cursor.execute("SELECT 1")
        db_status = "healthy"
    except Exception as e:
        logger.error(f"数据库健康检查失败: {e}")
        db_status = "unhealthy"

    return HealthResponse(
        status="healthy" if db_status == "healthy" else "degraded",
        service="hybrid-search",
        timestamp=time.time()
    )


@app.get("/", summary="根路径", description="服务根路径")
async def root():
    return {
        "message": "混合搜索服务正在运行",
        "timestamp": time.time(),
        "features": ["vector_search", "keyword_match", "exact_filter", "async_logging", "goods_code_logging"]
    }




def main():
    logger.info("启动混合搜索服务...")

    # 启动FastAPI服务
    uvicorn.run(
        "hybrid_search:app",
        host="0.0.0.0",
        port=8080,
        # log_level="info",
        # workers=4,
        reload=True
    )


if __name__ == "__main__":
    main()
