def calculate_dynamic_weights(input_data, importance_scores):
    """
    根据输入数据动态计算权重
    特殊映射规则：
    - min_day_rent_amount/max_day_rent_amount -> lease_amount
    - min_total_rent_amount/max_total_rent_amount -> total_amount
    """
    # 从输入数据中提取需要计算权重的变量
    extracted_vars = {}

    # 映射关系
    field_mapping = {
        "min_day_rent_amount": "lease_amount",
        "max_day_rent_amount": "lease_amount",
        "min_total_rent_amount": "total_amount",
        "max_total_rent_amount": "total_amount"
    }

    # 1. 检查filter中的字段
    if "filter" in input_data and isinstance(input_data["filter"], dict):
        filter_data = input_data["filter"]

        # 先处理直接匹配的字段
        for key in importance_scores.keys():
            if key in filter_data:
                value = filter_data[key]
                # 只有当值非None且非空时才考虑
                if _is_valid_value(value):
                    extracted_vars[key] = value

        # 再处理需要映射的字段
        for filter_key, mapped_key in field_mapping.items():
            if filter_key in filter_data:
                value = filter_data[filter_key]
                if _is_valid_value(value):
                    # 如果映射的目标键已经在重要性评分中
                    if mapped_key in importance_scores:
                        # 标记该变量存在
                        extracted_vars[mapped_key] = True
                        print(f"DEBUG: {filter_key} 映射到 {mapped_key}")

    # 2. 检查顶层的query字段
    if "query" in input_data:
        query_value = input_data["query"]
        if _is_valid_value(query_value):
            extracted_vars["query"] = query_value

    print(f"DEBUG - 提取的有效变量: {list(extracted_vars.keys())}")

    # 计算权重
    if not extracted_vars:
        return {}

    # 计算总重要性
    total_importance = 0
    for var in extracted_vars.keys():
        if var in importance_scores:
            total_importance += importance_scores[var]

    # 计算每个变量的权重
    weights = {}
    for var in extracted_vars.keys():
        if var in importance_scores and total_importance > 0:
            weights[var] = importance_scores[var] / total_importance
        else:
            weights[var] = 0

    return weights


def _is_valid_value(value):
    """
    检查值是否有效
    """
    if value is None:
        return False
    elif isinstance(value, list):
        return len(value) > 0
    elif isinstance(value, str):
        return bool(value.strip())
    elif isinstance(value, (int, float)):
        return True
    else:
        return False


def calculate_complete_weights(input_data):
    """
    计算完整的权重字典，未出现的变量权重为0
    """
    importance_scores = {
        "query": 5,
        "model_name": 5,
        "lease_term": 4,
        "lease_amount": 3,
        "total_amount": 3
    }

    # print("\n" + "=" * 60)
    # print("计算完整的权重字典")
    # print(f"输入数据: {input_data}")
    # print("-" * 60)

    # 首先计算出现的变量的权重
    dynamic_weights = calculate_dynamic_weights(input_data, importance_scores)

    # 创建完整权重字典
    complete_weights = {}
    for var in importance_scores.keys():
        if var in dynamic_weights:
            complete_weights[var] = dynamic_weights[var]
        else:
            complete_weights[var] = 0

    return complete_weights


if __name__ == '__main__':
    # 测试用例1: 基本用例
    param1 = {
        "query": "周租安卓手机",
        "key_word": "安卓手机256G",
        "namespace": "h5_zhifubao",
        "filter": {
            "brand_name": None,
            "type_name": "二手手机",
            "newness_degree": None,
            "model_name": None,
            "lease_term": None,
            "min_day_rent_amount": None,
            "max_day_rent_amount": None,
            "min_total_rent_amount": None,
            "max_total_rent_amount": None
        },
        "request_timestamp": 1764728017480
    }

    print("测试用例1: 只有query")
    result1 = calculate_complete_weights(param1)
    print(f"权重结果: {result1}")

    # 测试用例2: 有min_day_rent_amount
    param2 = {
        "query": "周租安卓手机",
        "filter": {
            "min_day_rent_amount": 100,
            "max_day_rent_amount": None,
            "model_name": "iPhone 15"
        }
    }

    print("\n" + "=" * 60)
    print("测试用例2: query + model_name + min_day_rent_amount")
    result2 = calculate_complete_weights(param2)
    print(f"权重结果: {result2}")
    # 预期: query:5, model_name:4, lease_amount:3
    # 权重: query=5/12=0.4167, model_name=4/12=0.3333, lease_amount=3/12=0.25

    # 测试用例3: 有min_total_rent_amount
    param3 = {
        "query": "租赁手机",
        "filter": {
            "min_total_rent_amount": 5000,
            "lease_term": [12, 24]
        }
    }

    print("\n" + "=" * 60)
    print("测试用例3: query + lease_term + min_total_rent_amount")
    result3 = calculate_complete_weights(param3)
    print(f"权重结果: {result3}")
    # 预期: query:5, lease_term:4, total_amount:3
    # 权重: query=5/12=0.4167, lease_term=4/12=0.3333, total_amount=3/12=0.25

    # 测试用例4: 所有相关字段都有值
    param4 = {
        "query": "安卓手机租赁",
        "filter": {
            "model_name": "Samsung S23",
            "lease_term": [12],
            "min_day_rent_amount": 50,
            "max_day_rent_amount": 100,
            "min_total_rent_amount": 2000,
            "max_total_rent_amount": 5000
        }
    }

    print("\n" + "=" * 60)
    print("测试用例4: 所有字段")
    result4 = calculate_complete_weights(param4)
    print(f"权重结果: {result4}")
    # 预期: query:5, model_name:4, lease_term:4, lease_amount:3, total_amount:3
    # 总重要性: 5+4+4+3+3=19
    # 权重: query=5/19=0.2632, model_name=4/19=0.2105, lease_term=4/19=0.2105,
    #       lease_amount=3/19=0.1579, total_amount=3/19=0.1579

    # 测试用例5: 只有金额范围字段
    param5 = {
        "filter": {
            "min_day_rent_amount": 50,
            "max_total_rent_amount": 3000
        }
    }

    print("\n" + "=" * 60)
    print("测试用例5: 只有金额范围字段")
    result5 = calculate_complete_weights(param5)
    print(f"权重结果: {result5}")
    # 预期: lease_amount:3, total_amount:3
    # 权重: lease_amount=3/6=0.5, total_amount=3/6=0.5