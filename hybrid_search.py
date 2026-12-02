import time
import ast
import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor
import requests
from typing import Dict, List, Optional, Any, Union
from alibabacloud_ha3engine_vector.client import Client
from alibabacloud_ha3engine_vector.models import Config
from fastapi import FastAPI, HTTPException, BackgroundTasks
from starlette.concurrency import run_in_threadpool
import uvicorn

from MMR_controller import SimpleMMRController
from ai_search_open_platform import text_to_embedding
from ai_search_open_platform_sparse import text_to_sparse
import numpy as np
from get_param_for_nacos import config_manager, env
from dbutils.pooled_db import PooledDB
import pymysql
from pymysql import cursors
from class_model import (FilterModel,
                         SearchRequest,
                         ResultItem,
                         ResponseParamModel,
                         SearchResponse,
                         HealthResponse,
                         ServiceInfoResponse,
                         IndexSearchRequest, IndexSearchResponse)
from calculate_weight import calculate_complete_weights
from concurrent.futures import ThreadPoolExecutor as _EmbeddingExecutor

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

# 初始化客户端
config = Config(
    endpoint="http://ha-cn-q9w4i0lth01.public.ha.aliyuncs.com",
    access_user_name="azj_bigdata",
    access_pass_word="fI3^cF0*lJ1!o"
)
client = Client(config)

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



class ProductionHybridSearch:
    """生产级混合搜索服务（向量召回 + 关键词模糊匹配 + 精确过滤）"""

    def __init__(self, client: Client):
        self.client = client
        # self.default_table_name = "goods_knowledge_02"
        self.default_table_name = config_manager.get_knowledge_store_config().get("table_name")
        self.dedupe_field = "goods_code"  # 固定去重字段
        self.top_k = 10
        self.vector_search_url = "http://ha-cn-q9w4i0lth01.public.ha.aliyuncs.com/vector-service/multi-query"
        self.index_search_url = "http://ha-cn-q9w4i0lth01.public.ha.aliyuncs.com/vector-service/fetch"
        self.auth_header = "Basic YXpqX2JpZ2RhdGE6ZkkzXmNGMCpsSjEhbw=="
        # 初始化MMR控制器
        self.mmr_controller = SimpleMMRController()

        # MMR配置
        self.enable_mmr = True  # 是否启用MMR
        # MMR平衡参数,准确性 : 多样性 = 7 : 3；Nacos缺配置时回退默认0.7，float()兼容字符串"0.7"
        self.mmr_lambda = float(config_manager.get_knowledge_store_config().get("mmr_lambda") or 0.7)

    def get_random_value(self, value_list: Optional[List[Any]]) -> Optional[Any]:
        """
        从列表中随机选择一个值
        Args:
            value_list: 值列表
        Returns:
            随机选择的值，如果列表为空返回None
        """
        if not value_list:
            return None
        return random.choice(value_list)

    def num_list_to_vector(self, num_list: List[Union[int, float]], decimals: int = 10) -> List[float]:
        """
        将数字列表转换为统计特征向量

        Args:
            num_list: 输入的数字列表
            decimals: 保留的小数位数

        Returns:
            List[float]: 统计特征向量 [最小值, 最大值, 平均值, 标准差, 1/4分位数, 中位数, 3/4分位数]
        """
        if not num_list:
            # 返回默认向量（全零）
            return [0.0] * 7

        try:
            # 确保所有元素都是数字类型
            num_list = [float(x) for x in num_list]

            # 计算各种统计量，并转换为Python原生类型
            min_val = float(np.min(num_list))
            max_val = float(np.max(num_list))
            mean_val = float(np.mean(num_list))
            std_val = float(np.std(num_list))
            q1 = float(np.percentile(num_list, 25))  # 1/4分位数
            median = float(np.median(num_list))  # 中位数
            q3 = float(np.percentile(num_list, 75))  # 3/4分位数

            # 生成统计量数组并四舍五入
            statistics_array = [
                round(min_val, decimals),
                round(max_val, decimals),
                round(mean_val, decimals),
                round(std_val, decimals),
                round(q1, decimals),
                round(median, decimals),
                round(q3, decimals)
            ]

            logger.info(f"数字列表 {num_list} 转换为统计向量: {statistics_array}")
            return statistics_array

        except Exception as e:
            logger.error(f"数字列表转换向量失败，列表: {num_list}，错误: {str(e)}")
            # 返回默认向量作为降级方案
            return [0.0] * 7



    def map_search_result_to_response(self, data: Any, goods_code: str = '', qudao: str = '') -> ResultItem:
        """
        将搜索结果的字段映射到响应格式（支持字典和对象）

        Args:
            data: 数据（字典或对象）
            goods_code: 商品编码（从 id 字段获取）

        Returns:
            ResultItem: 映射后的结果项
        """

        def get_field_value(field_name, default=''):
            """通用字段值获取方法"""
            if isinstance(data, dict):
                return data.get(field_name, default)
            elif hasattr(data, field_name):
                return getattr(data, field_name, default)
            else:
                return default

        def safe_int(value, default=0):
            """安全转换为整数"""
            if value is None:
                return default
            try:
                # 处理字符串 'null' 的情况
                if isinstance(value, str) and value.lower() == 'null':
                    return default
                return int(float(value))  # 先转float再转int，处理浮点数字符串
            except (ValueError, TypeError):
                return default

        def safe_float(value, default=0.0):
            """安全转换为浮点数"""
            if value is None:
                return default
            try:
                # 处理字符串 'null' 的情况
                if isinstance(value, str) and value.lower() == 'null':
                    return default
                return float(value)
            except (ValueError, TypeError):
                return default

        def safe_str(value, default=''):
            """安全转换为字符串"""
            if value is None:
                return default
            # 处理字符串 'null' 的情况
            if isinstance(value, str) and value.lower() == 'null':
                return default
            return str(value)

        def safe_json(value, default=None):
            """安全解析JSON字段：兼容 dict/list 对象、标准JSON字符串、单引号Python字典字符串"""
            if default is None:
                default = {}
            if value is None:
                return default
            # 本身就是 dict/list，直接返回（避免 str() 转成单引号 repr）
            if isinstance(value, (dict, list)):
                return value
            if isinstance(value, str):
                text = value.strip()
                if not text or text.lower() == 'null':
                    return default
                json_err = None
                try:
                    return json.loads(text)
                except (json.JSONDecodeError, ValueError) as e:
                    json_err = e
                # 兼容上游模板多拼的 '{,'：如 '"营销语句":"...",{,"租赁方案"' -> 删除多余的 '{,' 后重试
                if '",{,"' in text:
                    try:
                        return json.loads(text.replace('",{,"', '","'))
                    except (json.JSONDecodeError, ValueError):
                        pass
                # 兼容单引号 Python 字典字符串，如 "{'color': 'red'}"
                try:
                    parsed = ast.literal_eval(text)
                    if isinstance(parsed, (dict, list)):
                        return parsed
                except (ValueError, SyntaxError):
                    pass
                err_pos = getattr(json_err, 'pos', 100)
                logger.warning(
                    f"JSON字段解析失败，返回默认值: len={len(text)}, err={json_err}, "
                    f"around={text[max(0, err_pos - 50):err_pos + 50]!r}"
                )
            return default

        return ResultItem(
            goods_code=goods_code if goods_code else safe_str(get_field_value('goods_code')),
            channelno=qudao,
            merchant_type=safe_str(get_field_value('merchant_type')),
            leasemoldcode=safe_str(get_field_value('leasemoldcode')),
            is_relet=safe_str(get_field_value('is_relet')),
            relet_type=safe_str(get_field_value('relet_type')),
            category_all=safe_str(get_field_value('category_all')),
            product_title=safe_str(get_field_value('product_title', ''))[:100],
            brand_name=safe_str(get_field_value('brand_name')),
            model_name=safe_str(get_field_value('model_name')),
            newness_degree=safe_str(get_field_value('newness_degree')),
            specifications=safe_json(get_field_value('specifications')),
            send_addr_prov_code=safe_str(get_field_value('send_addr_prov_code')),
            send_addr_prov_name=safe_str(get_field_value('send_addr_prov_name')),
            send_addr_city_code=safe_str(get_field_value('send_addr_city_code')),
            send_addr_city_name=safe_str(get_field_value('send_addr_city_name')),
            spu_img=safe_str(get_field_value('spu_img')),
            goods_label=safe_str(get_field_value('goods_label', ''))[:50],
            marketing_statement=safe_str(get_field_value('marketing_statement')),
            lease_term=safe_int(get_field_value('lease_term', 0)),
            lease_amount=safe_float(get_field_value('lease_amount', 0)),
            goods_message=safe_json(get_field_value('goods_message'))
        )

    def index_search(self, request_data: IndexSearchRequest) -> IndexSearchResponse:
        """
        主键查询，根据goods_code去精确查询
        :param request_data:
        :return:
        """
        request_data.id_query = (request_data.id_query or "").strip() or None
        request_data.text_query = (request_data.text_query or "").strip() or None

        if request_data.id_query is not None and request_data.text_query is None:
            try:
                request_body = {
                    "tableName": self.default_table_name,
                    "ids": [
                        f"{request_data.id_query}"
                    ],
                    "includeVector": False,
                    "outputFields": ["goods_code", "product_title", "channelno", "merchant_type", "leasemoldcode",
                                     "is_relet", "relet_type", "category_all", "brand_name", "model_name",
                                     "send_addr_prov_name", "send_addr_city_name", "goods_label", "marketing_statement",
                                     "spu_img", "lowest_day_rent_amount", "highest_day_rent_amount", "newness_degree",
                                     "specifications", "lease_term", "lease_amount", "goods_message"]
                }
                logger.info(f"请求体为：{request_body}")
                # 构建请求头
                headers = {
                    "Authorization": self.auth_header,
                    "Content-Type": "application/json"
                }
                response = requests.post(
                    self.index_search_url,
                    headers=headers,
                    json=request_body,
                    timeout=30
                )
                # 检查响应状态
                if response.status_code == 200:
                    vector_results = response.json()
                    raw_items = vector_results.get('result', [])
                    logger.info(f"向量搜索成功，返回结果数量: {len(vector_results.get('result', []))}")

                    processed_results = self._process_results({"result": raw_items})

                    # 构建响应
                    response_obj = IndexSearchResponse(
                        application=request_data.application,
                        user_id=request_data.user_id,
                        request_param=(request_data.id_query if request_data.id_query is not None else request_data.text_query),
                        response_param=ResponseParamModel(
                            result=processed_results,
                            response_timestamp=int(time.time())
                        )
                    )

                    logger.info(f"主键搜索完成，返回 {len(processed_results)} 条结果")
                    return response_obj
                else:
                    logger.error(f"主键搜索失败，状态码: {response.status_code}, 响应: {response.text}")
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"主键搜索服务错误: {response.text}"
                    )

            except HTTPException:
                raise
            except requests.exceptions.Timeout as e:
                logger.error(f"主键搜索请求超时: {e}", exc_info=True)
                raise HTTPException(status_code=504, detail=f"主键搜索请求超时: {str(e)}")
            except requests.exceptions.ConnectionError as e:
                logger.error(f"主键搜索连接失败: {e}", exc_info=True)
                raise HTTPException(status_code=502, detail=f"主键搜索连接失败: {str(e)}")
            except requests.exceptions.RequestException as e:
                logger.error(f"主键搜索请求异常: {e}", exc_info=True)
                raise HTTPException(status_code=502, detail=f"主键搜索请求失败: {str(e)}")
            except Exception as e:
                logger.error(f"主键搜索失败: {e}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"主键搜索失败: {str(e)}")
        elif request_data.id_query is None and request_data.text_query is not None:
            try:
                # 生成稠密和稀疏向量（并发调用）
                query_embedding, (indices_list, values_list) = get_dense_and_sparse_embeddings(request_data.text_query)

                queries = []
                queries.append({
                    "indexName": "goods_message_str_vector",
                    "vector": query_embedding,
                    "sparseData": {
                        "count": [len(indices_list)],
                        "indices": indices_list,
                        "values": values_list
                    },
                    "namespace": request_data.channelno or "h5_zhifubao",
                    "weight": 1
                })
                logger.info(f"添加查询文本向量: {request_data.text_query}")

                request_body = {
                    "tableName": self.default_table_name,
                    "queries": queries,
                    "mode": "min",
                    "topK": 1,
                    "includeVector": False,
                    "outputFields": [
                        "goods_code", "product_title", "channelno", "merchant_type", "leasemoldcode",
                        "is_relet", "relet_type", "category_all", "brand_name", "model_name",
                        "send_addr_prov_name", "send_addr_city_name", "goods_label", "marketing_statement",
                        "spu_img", "lowest_day_rent_amount", "highest_day_rent_amount", "newness_degree",
                        "specifications", "lease_term", "lease_amount", "goods_message"  # 添加更多字段用于结果映射
                    ],

                    "proxima.hnsw.searcher.max_scan_ratio": 1,
                    "order": "DESC"
                }

                # 构建请求头
                headers = {
                    "Authorization": self.auth_header,
                    "Content-Type": "application/json"
                }
                # 发送POST请求到向量搜索服务
                response = requests.post(
                    self.vector_search_url,
                    headers=headers,
                    json=request_body,
                    timeout=30
                )
                # 检查响应状态
                if response.status_code == 200:
                    vector_results = response.json()
                    raw_items = vector_results.get('result', [])
                    logger.info(f"向量搜索成功，返回结果数量: {len(vector_results.get('result', []))}")

                    processed_results = self._process_results({"result": raw_items})

                    # 构建响应
                    response_obj = IndexSearchResponse(
                        application=request_data.application,
                        user_id=request_data.user_id,
                        request_param=(request_data.id_query if request_data.id_query is not None else request_data.text_query),
                        response_param=ResponseParamModel(
                            result=processed_results,
                            response_timestamp=int(time.time())
                        )
                    )

                    logger.info(f"商品名搜索完成，返回 {len(processed_results)} 条结果")
                    return response_obj
                else:
                    logger.error(f"商品名搜索失败，状态码: {response.status_code}, 响应: {response.text}")
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"商品名搜索服务错误: {response.text}"
                    )
            except HTTPException:
                raise
            except requests.exceptions.Timeout as e:
                logger.error(f"商品名搜索请求超时: {e}", exc_info=True)
                raise HTTPException(status_code=504, detail=f"商品名搜索请求超时: {str(e)}")
            except requests.exceptions.ConnectionError as e:
                logger.error(f"商品名搜索连接失败: {e}", exc_info=True)
                raise HTTPException(status_code=502, detail=f"商品名搜索连接失败: {str(e)}")
            except requests.exceptions.RequestException as e:
                logger.error(f"商品名搜索请求异常: {e}", exc_info=True)
                raise HTTPException(status_code=502, detail=f"商品名搜索请求失败: {str(e)}")
            except Exception as e:
                logger.error(f"商品名搜索失败: {e}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"商品名搜索失败: {str(e)}")
        else:
            raise HTTPException(status_code=400, detail="id_query 和 text_query 必须且只能提供一个非空值")





    def hybrid_search(self, request_data: SearchRequest) -> SearchResponse:
        """
        混合搜索方法（向量召回 + 关键词模糊匹配 + 精确过滤）

        Args:
            request_data: 搜索请求数据
        Returns:
            SearchResponse: 搜索响应
        """
        try:
            # 判断是否应该应用MMR，开关需要开启
            apply_mmr= self.enable_mmr and self.mmr_controller.should_apply_mmr(request_data)
            original_top_k = request_data.return_top_k or self.top_k

            # 如果需要MMR，修改返回数量为原来的两倍，并获取向量
            if apply_mmr:
                final_k = original_top_k   # 最终返回数量
                # Nacos缺配置回退默认2倍；int()兼容字符串配置，
                # 避免 original_top_k * None 抛 TypeError 或 * "2" 发生字符串重复
                search_top_k = original_top_k * int(config_manager.get_knowledge_store_config().get("mmr_top") or 2)  # 搜索时获取更多结果
                include_vector = True  # 需要获取向量
                logger.info(f"启用MMR: 搜索{search_top_k}个结果，最终返回{final_k}个")
            else:
                search_top_k = original_top_k
                final_k = original_top_k
                include_vector = False
                logger.info(f"不启用MMR: 搜索{search_top_k}个结果，直接返回")

            # 构建向量查询列表
            queries = []

            # 1. 处理查询文本和关键词的向量
            if request_data.request_param.query:
                query_text = request_data.request_param.query
                if request_data.request_param.key_word:
                    query_text += f" {request_data.request_param.key_word}"
                if request_data.request_param.filter and request_data.request_param.filter.model_name:
                    query_text += f" {request_data.request_param.filter.model_name}"
                if request_data.request_param.filter and request_data.request_param.filter.newness_degree:
                    query_text += f" {request_data.request_param.filter.newness_degree}"
                if request_data.request_param.filter and request_data.request_param.filter.brand_name:
                    query_text += f" {request_data.request_param.filter.brand_name}"
                if request_data.request_param.filter and request_data.request_param.filter.type_name:
                    query_text += f" {request_data.request_param.filter.type_name}"

                # 生成稠密和稀疏向量（并发调用）
                query_embedding, (indices_list, values_list) = get_dense_and_sparse_embeddings(query_text)

                queries.append({
                    "indexName": "goods_message_str_vector",
                    "vector": query_embedding,
                    "sparseData": {
                        "count": [len(indices_list)],
                        "indices": indices_list,
                        "values": values_list
                    },
                    "namespace": request_data.channelno or "h5_zhifubao",
                    "weight": calculate_complete_weights(request_data.request_param.model_dump()).get("query")
                })
                logger.info(f"添加查询文本向量: {query_text}")

            # 2. 处理型号名称的向量
            if (request_data.request_param.filter and
                    request_data.request_param.filter.model_name):
                model_name = request_data.request_param.filter.model_name

                # 生成稠密和稀疏向量（并发调用）
                model_embedding, (model_indices, model_values) = get_dense_and_sparse_embeddings(model_name)

                queries.append({
                    "indexName": "model_name_vector",
                    "vector": model_embedding,
                    "sparseData": {
                        "count": [len(model_indices)],
                        "indices": model_indices,
                        "values": model_values
                    },
                    "namespace": request_data.channelno or "h5_zhifubao",
                    "weight": calculate_complete_weights(request_data.request_param.model_dump()).get("model_name")
                })
                logger.info(f"添加型号名称向量: {model_name}")


            # 构建过滤条件
            filter_conditions = []


            # 添加新旧程度\品牌过滤过滤
            if request_data.request_param.filter:
                if request_data.request_param.filter.brand_name:
                    brand_name = request_data.request_param.filter.brand_name
                    # 如果只有一个品牌，直接添加
                    if len(brand_name) == 1:
                        filter_conditions.append(f"brand_name='{brand_name[0]}'")
                    else:
                        # 多个新旧程度使用 OR 连接
                        brand_conditions = [f"brand_name='{brand}'" for brand in brand_name]
                        filter_conditions.append(f"({' OR '.join(brand_conditions)})")
                if request_data.request_param.filter.newness_degree:
                    newness_degree = request_data.request_param.filter.newness_degree
                    # 如果只有一个类目，直接添加
                    if len(newness_degree) == 1:
                        filter_conditions.append(f"newness_degree='{newness_degree[0]}'")
                    else:
                        # 多个类目使用 OR 连接
                        type_canditions = [f"newness_degree='{newness}'" for newness in newness_degree]
                        filter_conditions.append(f"({' OR '.join(type_canditions)})")
                if request_data.request_param.filter.type_name:
                    type_name = request_data.request_param.filter.type_name
                    if len(type_name) == 1:
                        filter_conditions.append(f"type_name='{type_name[0]}'")
                    else:
                        # 多个类目使用 OR 连接
                        type_name_item_canditions = [f"type_name='{type_name_item}'" for type_name_item in type_name]
                        filter_conditions.append(f"({' OR '.join(type_name_item_canditions)})")

                if request_data.request_param.filter.lease_term:
                    lease_term_list = request_data.request_param.filter.lease_term
                    # 如果只有一个类目，直接添加
                    if len(lease_term_list) == 1:
                        filter_conditions.append(f"contain(lease_term_vector,'{int(lease_term_list[0])}')")
                    else:
                        lease_term_str = '|'.join(map(str, lease_term_list))
                        filter_conditions.append(f"contain(lease_term_vector,'{lease_term_str}')")
                if not request_data.request_param.filter.lease_term\
                    and request_data.request_param.filter.min_day_rent_amount:
                    lowest_day_rent_amount = float(request_data.request_param.filter.min_day_rent_amount)
                    filter_conditions.append(f"highest_day_rent_amount >= {lowest_day_rent_amount}")
                if not request_data.request_param.filter.lease_term \
                        and request_data.request_param.filter.max_day_rent_amount:
                    max_day_rent_amount = float(request_data.request_param.filter.max_day_rent_amount)
                    filter_conditions.append(f"highest_day_rent_amount <= {max_day_rent_amount}")
                if not request_data.request_param.filter.lease_term \
                        and request_data.request_param.filter.min_total_rent_amount:
                    min_total_rent_amount = float(request_data.request_param.filter.min_total_rent_amount)
                    filter_conditions.append(f" total_amount_max >= {min_total_rent_amount}")
                if not request_data.request_param.filter.lease_term \
                        and request_data.request_param.filter.max_total_rent_amount:
                    max_total_rent_amount = float(request_data.request_param.filter.max_total_rent_amount)
                    filter_conditions.append(f" total_amount_max <= {max_total_rent_amount}")


                # # 添加三级渠道过滤
                # if request_data.leasemoldcode:
                #     if len(request_data.leasemoldcode) == 1:
                #         filter_conditions.append(f"leasemoldcode='{request_data.leasemoldcode[0]}'")
                #     else:
                #         leasemold_conditions = [f"leasemoldcode='{code}'" for code in request_data.leasemoldcode]
                #         filter_conditions.append(f"({' OR '.join(leasemold_conditions)})")
                # 添加商户合作类型过滤
                if request_data.request_param.filter.merchant_type:
                    merchant_type = str(request_data.request_param.filter.merchant_type)
                    filter_conditions.append(f"merchant_type = '{merchant_type}'")

                # 添加发货城市过滤
                if request_data.request_param.filter.send_addr_city_name:
                    send_addr_city_name = str(request_data.request_param.filter.send_addr_city_name)
                    filter_conditions.append(f"send_addr_city_name = '{send_addr_city_name}'")

            # 构建请求体
            request_body = {
                "tableName": self.default_table_name,
                "queries": queries,
                "mode": "min",
                "topK": search_top_k,
                "includeVector": include_vector,
                "outputFields": [
                    "goods_code", "product_title", "channelno", "merchant_type", "leasemoldcode",
                    "is_relet", "relet_type", "category_all", "brand_name", "model_name",
                    "send_addr_prov_name", "send_addr_city_name", "goods_label", "marketing_statement",
                    "spu_img", "lowest_day_rent_amount", "highest_day_rent_amount", "newness_degree",
                    "specifications", "lease_term", "lease_amount", "goods_message"  # 添加更多字段用于结果映射
                ],

                "proxima.hnsw.searcher.max_scan_ratio": 1,
                "order": "DESC"
            }
            logger.info(f"有过滤条件，添加到请求体{filter_conditions}")

            # 如果有过滤条件，添加到请求体
            if filter_conditions:
                request_body["filter"] = " AND ".join(filter_conditions)
                logger.info(f"添加过滤条件: {request_body['filter']}")

            # 构建请求头
            headers = {
                "Authorization": self.auth_header,
                "Content-Type": "application/json"
            }

            # logger.info(f"发送向量搜索请求: {self.vector_search_url}")
            # logger.info(f"请求体: {json.dumps(request_body, ensure_ascii=False)}")

            # 发送POST请求到向量搜索服务
            response = requests.post(
                self.vector_search_url,
                headers=headers,
                json=request_body,
                timeout=30
            )

            # 检查响应状态
            if response.status_code == 200:
                vector_results = response.json()
                raw_items = vector_results.get('result', [])
                logger.info(f"向量搜索成功，返回结果数量: {len(vector_results.get('result', []))}")

                # 如果需要应用MMR
                if apply_mmr and len(raw_items) > final_k:
                    try:
                        # 复用外层已计算的查询向量，避免重复调用 embedding 接口
                        query_vector = query_embedding

                        # 应用MMR重排
                        reranked_items = self.mmr_controller.apply_mmr_reranking(
                            items=raw_items,
                            query_vector=query_vector,
                            final_k=final_k,
                            lambda_param=self.mmr_lambda
                        )

                        # 使用重排后的结果
                        processed_results = self._process_results({
                            "result": reranked_items,
                        })
                        logger.info(f"MMR重排完成: 从{len(raw_items)}个中选择{len(processed_results)}个")
                    except Exception as e:
                        logger.error(f"MMR重排失败，使用原始结果: {e}")
                        # 如果MMR失败，使用原始结果的前final_k个
                        processed_results = self._process_results({
                            'result': raw_items[:final_k]
                        })
                else:
                    # 不应用MMR，使用原始结果的前final_k个
                    processed_results = self._process_results({"result": raw_items[:final_k]})


                # # 处理向量搜索结果
                # processed_results = self._process_results(vector_results)

                # 构建响应
                response_obj = SearchResponse(
                    application=request_data.application,
                    user_id=request_data.user_id,
                    channelno=request_data.channelno,
                    request_param=request_data.request_param,
                    leasemoldcode=request_data.leasemoldcode,
                    response_param=ResponseParamModel(
                        result=processed_results,
                        response_timestamp=int(time.time())
                    )
                )

                logger.info(f"混合搜索完成，返回 {len(processed_results)} 条结果")
                return response_obj
            else:
                logger.error(f"向量搜索失败，状态码: {response.status_code}, 响应: {response.text}")
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"向量搜索服务错误: {response.text}"
                )

        except HTTPException:
            raise
        except requests.exceptions.Timeout as e:
            logger.error(f"向量搜索请求超时: {e}", exc_info=True)
            raise HTTPException(status_code=504, detail=f"向量搜索请求超时: {str(e)}")
        except requests.exceptions.ConnectionError as e:
            logger.error(f"向量搜索连接失败: {e}", exc_info=True)
            raise HTTPException(status_code=502, detail=f"向量搜索连接失败: {str(e)}")
        except requests.exceptions.RequestException as e:
            logger.error(f"向量搜索请求异常: {e}", exc_info=True)
            raise HTTPException(status_code=502, detail=f"向量搜索请求失败: {str(e)}")
        except Exception as e:
            logger.error(f"混合搜索失败: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"混合搜索失败: {str(e)}")

    def _process_results(self, raw_results: Any) -> List[ResultItem]:
        """处理原始结果"""
        if not raw_results:
            return []

        # logger.info(f"数据类型: {type(raw_results)}")
        # logger.info(f"数据内容: {raw_results}")

        try:
            # 如果 raw_results 是字符串，先解析为字典
            if isinstance(raw_results, str):
                data = json.loads(raw_results)
            else:
                data = raw_results

            # 从解析后的数据中提取结果项
            if isinstance(data, dict):
                # 从字典中获取 result 字段
                items = data.get('result', [])
                logger.info(f"从 result 字段获取到 {len(items)} 条数据")
            else:
                logger.warning(f"未知的数据类型: {type(data)}")
                items = []

            processed = []
            seen_goods_codes = set()

            for item in items:
                # 注意：item 现在是字典，需要从 id 和 fields 中获取数据
                if isinstance(item, dict):
                    # 从 id 字段获取商品编码
                    goods_code = item.get('id', '')
                    qudao = item.get('namespace', '')

                    # 从 fields 字段获取其他属性
                    fields = item.get('fields', {})

                    # 如果 fields 中有 goods_code，优先使用 fields 中的（但根据数据应该没有）
                    if not goods_code:
                        goods_code = fields.get('goods_code', '')

                    # 客户端验证去重
                    if goods_code and goods_code in seen_goods_codes:
                        logger.warning(f"发现重复商品编码: {goods_code}")
                        continue

                    seen_goods_codes.add(goods_code)

                    try:
                        # 映射到响应格式，同时传递 id 和 fields 数据
                        result_item = self.map_search_result_to_response(fields, goods_code, qudao)
                        processed.append(result_item)
                    except Exception as e:
                        logger.error(f"映射商品 {goods_code} 失败，错误: {str(e)}")
                        # 跳过这个商品，继续处理下一个
                        continue
                else:
                    logger.warning(f"跳过无效的 item: {item}")

            # logger.info(f"去重验证: 共处理 {len(items)} 条原始数据，去重后 {len(processed)} 条")
            return processed

        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败: {e}")
            return []
        except Exception as e:
            logger.error(f"处理结果时发生错误: {e}")
            return []


# 创建FastAPI应用和搜索实例
app = FastAPI(
    title="混合搜索服务",
    description="基于FastAPI的混合搜索服务，支持向量召回、关键词模糊匹配和精确过滤",
    version="1.0.0"
)

search_engine = ProductionHybridSearch(client)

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
    start_time = time.time()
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

        if config_manager.get_knowledge_store_config().get("is_debug") == 1:
            config_debug = ["CP101012025090205","CP105012025121245","CP108012025121247","CP106012025121246","CP104012025121244","CP103012025121243","CP109012025121248","CP501012025120501","CP303012025090303","CP1213213012025111301","CP1213213012025111202","CP101012025090806","CP303012025102202","CP101012025092508","CP101012025092507","CP203012025092506","CP102012025091202","CP903012024091044","CP101012025090606","CP101012025090605","CP101012025090604","CP101012025090603","CP101012025090602","CP101012025090601","P0000036201","CP303012025032005","CP303012025081501","CP303012025051201","CP205012025081201","CP101012025050902","CP103012025060402","CP101012025071401","CP203012025080402","CP501012025071802","ID20230711153151071","CP110012025052801","CP101012025052001","P0000066608","ID2024012318321701","CP103012025060401","CP201012025011001","CP501012025042301","CP101012024120211","CP102012024091201","CP110012024091202","CP201012025032109","CP203012025032108","CP202012025032107","CP101012024120301","CP119012025030572","ID20240613144003064C7","CP112012024091890","ID2024051410041607","ID2024051410041607C4","ID20240523105847048","P0000103501","ID2024051410041606C10","ID2024051410041606","CP997022024110745","CP214012024121002","CP696012024120503","CP696012024120502"]
            for i in range(len(response_data.response_param.result)):
                response_data.response_param.result[i].goods_code = random.choice(config_debug)
                logger.info("debug已经打开了,这是debug数据")


        # 计算响应时间戳
        response_timestamp = int(time.time()*1000)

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
            status="success",
            error_message=None,
            result_count=result_count
        )

        # 计算并记录总耗时
        total_time_ms = (time.time() - start_time) * 1000
        logger.info(f"搜索完成: user_id={request_data.user_id}, "
                    f"结果数量={result_count}, "
                    f"耗时={total_time_ms:.2f}ms")

        return response_data

    except Exception as e:
        # 计算响应时间戳
        response_timestamp = int(time.time())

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

        # 添加后台任务存储错误日志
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
        connection = get_mysql_connection()
        cursor = connection.cursor()
        cursor.execute("SELECT 1")
        cursor.close()
        connection.close()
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
