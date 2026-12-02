from alibabacloud_tea_openapi.models import Config
from alibabacloud_searchplat20240529.client import Client
from alibabacloud_searchplat20240529.models import GetTextSparseEmbeddingRequest

# 模块级别初始化客户端（避免每次调用都重建连接）
_sparse_config = Config(bearer_token="OS-iq7sv9h02i4j1yyb",
                        endpoint="default-0kh.platform-cn-shanghai.opensearch.aliyuncs.com",
                        protocol="http")
_sparse_client = Client(config=_sparse_config)


def text_to_sparse(text):
    # --------------- 请求体参数 ---------------
    request = GetTextSparseEmbeddingRequest(input=[text], input_type="query", return_token=True)

    # default 替换工作空间名称, ops-text-sparse-embedding-001: 服务id
    response = _sparse_client.get_text_sparse_embedding("default", "ops-text-sparse-embedding-001", request)
    # print(response)
    indices_list = []
    values_list = []
    for items in sorted(response.body.result.sparse_embeddings[0].embedding, key=lambda x: x.token_id):
        # print(items)
        indices_list.append(items.token_id)
        values_list.append(items.weight)
    # print(response.body.result.sparse_embeddings)
    # print((indices_list,values_list))
    return indices_list,values_list

if __name__ == '__main__':
    result = text_to_sparse("7.835，30.5424，60，90.67444，180")
    print(result)
    print(result[0])
    print(result[1])
