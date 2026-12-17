from typing import Dict, List, Optional, Any, Union
import time
import random
from class_model import SearchLog
import asyncio
from concurrent.futures import ThreadPoolExecutor
import uvicorn

from hybrid_search import executor, logger


async def log_search_async(
        application: str,
        user_id: str,
        channelno: str,
        query: str,
        key_word: Optional[str],
        namespace: Optional[str],
        request_params: Dict[str, Any],
        response_params: Dict[str, Any],
        request_timestamp: int,
        response_timestamp: int,
        status: str = "success",
        error_message: Optional[str] = None,
        result_count: int = 0,
        latency_ms: Optional[int] = None
):
    """
    异步存储搜索日志到MySQL

    Args:
        application: 应用名称
        user_id: 用户ID
        channelno: 渠道号
        query: 查询文本
        key_word: 关键词
        namespace: 命名空间
        request_params: 请求参数
        response_params: 响应参数
        request_timestamp: 请求时间戳
        response_timestamp: 响应时间戳
        status: 状态（success/failed）
        error_message: 错误信息
        result_count: 结果数量
        latency_ms: 服务端用单调时钟测得的耗时（毫秒）
    """
    try:
        # 生成日志ID和请求ID
        log_id = f"LOG_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
        request_id = f"REQ_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"

        if latency_ms is None:
            latency_ms = response_timestamp - request_timestamp

        # 创建日志记录
        search_log = SearchLog(
            log_id=log_id,
            request_id=request_id,
            application=application,
            user_id=user_id,
            channelno=channelno,
            query=query,
            key_word=key_word,
            namespace=namespace,
            request_params=request_params,
            response_params=response_params,
            request_timestamp=request_timestamp,
            response_timestamp=response_timestamp,
            latency_ms=latency_ms,
            status=status,
            error_message=error_message,
            result_count=result_count,
            created_time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        )

        # 在线程池中执行数据库操作
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            executor,
            lambda: _save_search_log_to_db(search_log)
        )

        logger.info(f"搜索日志已异步存储: 已关闭")


    except Exception as e:
        logger.error(f"存储搜索日志失败: {str(e)}", exc_info=True)


def _save_search_log_to_db(search_log: SearchLog):

    logger.info(f"访问记录：{search_log.model_dump_json()}")
    pass