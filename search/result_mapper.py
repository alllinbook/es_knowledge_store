"""各搜索后端共用的商品字段转换、异常隔离及去重。"""
import ast
import json
import logging
from typing import Any, List

from fastapi import HTTPException

from class_model import ResultItem


logger = logging.getLogger(__name__)


def map_search_result_to_response(data: Any, goods_code: str = '', qudao: str = '') -> ResultItem:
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

    def parse_json(value, default=None):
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

    def safe_json(value):
        parsed = parse_json(value)
        # ResultItem 只接受字符串、字典或 None，数组以 JSON 文本保留。
        if isinstance(parsed, list):
            return json.dumps(parsed, ensure_ascii=False)
        return parsed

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

def process_results(raw_results: Any) -> List[ResultItem]:
    """校验响应结构，隔离无效商品，并按首次成功转换的顺序去重。"""
    if isinstance(raw_results, str):
        try:
            raw_results = json.loads(raw_results)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail="搜索服务响应格式异常") from exc

    if not isinstance(raw_results, dict) or not isinstance(raw_results.get("result"), list):
        raise HTTPException(status_code=502, detail="搜索服务响应格式异常")

    items = raw_results["result"]
    processed = []
    seen_goods_codes = set()
    for index, item in enumerate(items):
        try:
            if not isinstance(item, dict):
                raise ValueError("商品记录格式异常")
            fields = item.get("fields", {})
            if not isinstance(fields, dict):
                raise ValueError("商品字段格式异常")
            goods_code = item.get("id") or fields.get("goods_code")
            if not isinstance(goods_code, str) or not goods_code.strip():
                raise ValueError("商品编码无效")
            if goods_code in seen_goods_codes:
                continue

            result_item = map_search_result_to_response(
                fields, goods_code, item.get("namespace", "")
            )
        except Exception as exc:
            logger.warning("跳过无效商品 index=%d error=%s", index, type(exc).__name__)
            continue

        processed.append(result_item)
        seen_goods_codes.add(goods_code)

    if items and not processed:
        raise HTTPException(status_code=502, detail="搜索服务返回的商品全部解析失败")
    return processed
