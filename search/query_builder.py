"""HA3 查询文本和过滤表达式。保留现有输入顺序和过滤规则。"""
from typing import Optional

from class_model import FilterModel, RequestParamModel


def build_query_text(params: RequestParamModel) -> str:
    parts = [params.query, params.key_word]
    filters = params.filter
    if filters:
        parts.extend([
            filters.model_name, filters.newness_degree, filters.brand_name, filters.type_name
        ])
    # 列表沿用原来的字符串表示，避免改变向量模型输入。
    return " ".join(str(value) for value in parts if value)


def build_filter(filters: Optional[FilterModel]) -> str:
    if not filters:
        return ""

    conditions = []
    for field in ("brand_name", "newness_degree", "type_name"):
        values = getattr(filters, field)
        if values:
            terms = [f"{field}='{value}'" for value in values]
            conditions.append(terms[0] if len(terms) == 1 else f"({' OR '.join(terms)})")

    # 有租期时不同时下发租金范围；金额上下界沿用旧版的最大值字段。
    if filters.lease_term:
        terms = "|".join(map(str, filters.lease_term))
        conditions.append(f"contain(lease_term_vector,'{terms}')")
    else:
        if filters.min_day_rent_amount:
            conditions.append(f"highest_day_rent_amount >= {float(filters.min_day_rent_amount)}")
        if filters.max_day_rent_amount:
            conditions.append(f"highest_day_rent_amount <= {float(filters.max_day_rent_amount)}")
        if filters.min_total_rent_amount:
            conditions.append(f" total_amount_max >= {float(filters.min_total_rent_amount)}")
        if filters.max_total_rent_amount:
            conditions.append(f" total_amount_max <= {float(filters.max_total_rent_amount)}")

    if filters.merchant_type:
        conditions.append(f"merchant_type = '{filters.merchant_type}'")
    if filters.send_addr_city_name:
        conditions.append(f"send_addr_city_name = '{filters.send_addr_city_name}'")
    return " AND ".join(conditions)
