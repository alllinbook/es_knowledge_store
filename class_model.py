from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any, Union

class SearchLog(BaseModel):
    """搜索日志模型"""
    log_id: Optional[str] = None
    request_id: Optional[str] = None
    application: str
    user_id: str
    channelno: str
    query: str
    key_word: Optional[str] = None
    namespace: Optional[str] = None
    request_params: Dict[str, Any]
    response_params: Dict[str, Any]
    request_timestamp: int
    response_timestamp: int
    latency_ms: int
    status: str = "success"
    error_message: Optional[str] = None
    result_count: int = 0
    created_time: Optional[str] = None

class FilterModel(BaseModel):
    """过滤器模型"""
    brand_name: Optional[List[str]] = Field(default=None, description="品牌名称列表")
    type_name: Optional[List[str]] = Field(default=None, description="商品类型列表")
    newness_degree: Optional[List[str]] = Field(default=None, description="新旧程度列表")
    model_name: Optional[str] = Field(default=None, description="商品型号列表")
    lease_term: Optional[List[int]] = Field(default=None, description="租赁期限列表")
    min_day_rent_amount: Optional[float] = Field(default=None, description="最小日租金")
    max_day_rent_amount: Optional[float] = Field(default=None, description="最大日租金")
    min_total_rent_amount: Optional[float] = Field(default=None, description="最小总租金")
    max_total_rent_amount: Optional[float] = Field(default=None, description="最大总租金")
    merchant_type: Optional[int] = Field(default=None, description="商户合作类型")
    send_addr_city_name: Optional[str] = Field(default=None, description="发货城市名称")

class RequestParamModel(BaseModel):
    """请求参数模型"""
    query: str = Field(..., description="搜索查询文本")
    key_word: Optional[str] = Field(default=None, description="关键词")
    namespace: Optional[str] = Field(..., description="命名空间")
    filter: Optional[FilterModel] = Field(default=None, description="过滤条件")
    request_timestamp: int = Field(..., description="请求时间戳")

class SearchRequest(BaseModel):
    """搜索请求模型"""
    application: str = Field(..., description="应用名称")
    user_id: str = Field(..., description="用户ID")
    channelno: str = Field(..., description="渠道号")
    leasemoldcode: Optional[List[str]] = Field(default=None, description="三级渠道")
    return_top_k: int = Field(..., description="返回的数据量")
    request_param: RequestParamModel = Field(..., description="请求参数")

class ResultItem(BaseModel):
    """搜索结果项模型"""
    goods_code: str = Field(..., description="商品编码")
    channelno: str = Field(..., description="渠道号")
    merchant_type: str = Field(..., description="商户类型")
    leasemoldcode: str = Field(..., description="三级渠道号")
    is_relet: str = Field(..., description="是否支持续租：1支持，0不支持")
    relet_type: str = Field(..., description="续租类型 1续租到期赠送 2续租到期买断/归还/再续租 3固定续租价值 4固定续租年收益率")
    category_all: str = Field(..., description="类目体系")
    product_title: str = Field(..., description="商品标题")
    brand_name: str = Field(..., description="品牌名称")
    model_name: str = Field(..., description="型号名称")
    newness_degree: str = Field(..., description="新旧程度")
    specifications: Optional[Union[str, dict]] = Field(..., description="规格和结构体")
    send_addr_prov_code: str = Field(..., description="商家默认发货省份")
    send_addr_prov_name: str = Field(..., description="商家默认发货省份")
    send_addr_city_code: str = Field(..., description="商家默认发货城市")
    send_addr_city_name: str = Field(..., description="商家默认发货城市")
    spu_img: str = Field(..., description="spu图片")
    goods_label: str = Field(..., description="商品标签")
    marketing_statement: str = Field(..., description="营销语句")
    lease_term: int = Field(..., description="租赁期限，不可用")
    lease_amount: float = Field(..., description="租赁金额，不可用")
    goods_message: Optional[Union[str, dict]] = Field(..., description="大模型知识结构体")

class ResponseParamModel(BaseModel):
    """响应参数模型"""
    result: List[ResultItem] = Field(..., description="搜索结果")
    response_timestamp: int = Field(..., description="响应时间戳")

class SearchResponse(BaseModel):
    """搜索响应模型"""
    application: str = Field(..., description="应用名称")
    user_id: str = Field(..., description="用户ID")
    channelno: str = Field(..., description="渠道号")
    leasemoldcode: Optional[List[str]] = Field(default=None, description="三级渠道")
    request_param: RequestParamModel = Field(..., description="请求参数")
    response_param: ResponseParamModel = Field(..., description="响应参数")

class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str
    service: str
    timestamp: float

class ServiceInfoResponse(BaseModel):
    """服务信息响应模型"""
    service: str
    version: str
    features: Dict[str, Any]
    timestamp: float

class IndexSearchRequest(BaseModel):
    """主键查询参数模型"""
    application: str = Field(..., description="应用名称")
    user_id: str = Field(..., description="用户ID")
    channelno: str = Field(..., description="渠道")
    id_query: Optional[str] = Field(default=None, description="主键字符串")
    text_query: Optional[str] = Field(default=None, description="文本查询字符串")
    request_timestamp: int = Field(..., description="请求时间戳")

class IndexSearchResponse(BaseModel):
    application: str = Field(..., description="应用名称")
    user_id: str = Field(..., description="用户id")
    request_param: str = Field(..., description="应用的请求参数")
    response_param: ResponseParamModel = Field(...,description="响应参数")