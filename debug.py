# -*- coding: utf-8 -*-
"""
测试 /api/index_search 接口
覆盖两种模式：
1. id_query   主键精确查询（走 HA3 /vector-service/fetch）
2. text_query 文本向量查询（走 HA3 /vector-service/multi-query，topK=1）

使用方法：
    先启动服务（python hybrid_search.py 或 run.py，默认端口 8080），然后执行：
    python test_index_search.py
    可通过环境变量修改服务地址和测试用的 goods_code：
    $env:BASE_URL="http://127.0.0.1:8080"; $env:TEST_GOODS_CODE="CP101012025090205"; python test_index_search.py
"""
import os
import sys
import time
import json
import requests

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8080")
TEST_GOODS_CODE = os.environ.get("TEST_GOODS_CODE", "ID20240111192947081")


def build_payload(id_query=None, text_query=None):
    """构造 IndexSearchRequest 请求体（application/user_id/channelno/request_timestamp 为必传）"""
    return {
        "application": "test_app",
        "user_id": "test_user_001",
        "channelno": "h5_zhifubao",
        "id_query": id_query,
        "text_query": text_query,
        "request_timestamp": int(time.time() * 1000)
    }


def print_response(name, resp, elapsed_ms):
    print(f"\n===== {name} =====")
    print(f"状态码: {resp.status_code}, 耗时: {elapsed_ms:.2f}ms")
    if resp.status_code != 200:
        print(f"错误响应: {resp.text}")
        return False

    data = resp.json()
    # 校验响应结构
    assert "application" in data and "response_param" in data, "响应缺少必要字段"
    results = data["response_param"]["result"]
    print(f"返回结果数量: {len(results)}")
    for item in results:
        print(json.dumps({
            "goods_code": item.get("goods_code"),
            "product_title": item.get("product_title"),
            "brand_name": item.get("brand_name"),
            "model_name": item.get("model_name"),
            "lease_amount": item.get("lease_amount")
        }, ensure_ascii=False, indent=2))
    return True


def test_id_query():
    """模式1：主键查询"""
    payload = build_payload(id_query=TEST_GOODS_CODE)
    print(f"\n请求体: {json.dumps(payload, ensure_ascii=False)}")
    start = time.time()
    resp = requests.post(f"{BASE_URL}/api/index_search", json=payload, timeout=60)
    return print_response(f"主键查询 id_query={TEST_GOODS_CODE}", resp, (time.time() - start) * 1000)


def test_text_query():
    """模式2：文本向量查询"""
    payload = build_payload(text_query="苹果笔记本电脑")
    print(f"\n请求体: {json.dumps(payload, ensure_ascii=False)}")
    start = time.time()
    resp = requests.post(f"{BASE_URL}/api/index_search", json=payload, timeout=60)
    return print_response("文本查询 text_query=苹果笔记本电脑", resp, (time.time() - start) * 1000)


def test_invalid_params():
    """模式3：非法参数（id_query 与 text_query 同时为空，预期服务端返回 400）"""
    payload = build_payload()
    start = time.time()
    resp = requests.post(f"{BASE_URL}/api/index_search", json=payload, timeout=60)
    print(f"\n===== 非法参数测试 =====")
    print(f"状态码: {resp.status_code}（预期 400）, 耗时: {(time.time() - start) * 1000:.2f}ms")
    print(f"响应: {resp.text}")
    return resp.status_code == 400


if __name__ == "__main__":
    results = {}
    try:
        results["主键查询"] = test_id_query()
        results["文本查询"] = test_text_query()
        results["非法参数"] = test_invalid_params()
    except requests.exceptions.ConnectionError:
        print(f"\n无法连接服务 {BASE_URL}，请确认服务已启动（python hybrid_search.py）")
        sys.exit(1)

    print("\n===== 测试结果汇总 =====")
    all_pass = True
    for name, passed in results.items():
        print(f"{name}: {'通过' if passed else '失败'}")
        all_pass = all_pass and passed
    sys.exit(0 if all_pass else 1)
