import time

from alibabacloud_tea_openapi.models import Config
from alibabacloud_searchplat20240529.client import Client
from alibabacloud_searchplat20240529.models import GetTextEmbeddingRequest

# 模块级别初始化客户端（避免每次调用都重建连接）
_dense_config = Config(bearer_token="OS-iq7sv9h02i4j1yyb",
                       # endpoint: 配置统一的请求入口 需要去掉http://
                       endpoint="default-0kh.platform-cn-shanghai.opensearch.aliyuncs.com",
                       # 支持 protocol 配置 HTTPS/HTTP
                       protocol="http")
_dense_client = Client(config=_dense_config)

def text_to_embedding(text: str) -> str:
    request = GetTextEmbeddingRequest(input=[text], input_type="query")

    # default：替换工作空间名称, ops-text-embedding-001: 服务id
    response = _dense_client.get_text_embedding("default", "ops-text-embedding-zh-001", request)
    return (response.body.result.embeddings[0].embedding)




if __name__ == '__main__':
    start_time = time.time()
    # token配置，endpoint配置
    result= text_to_embedding("演唱会相机")
    print(result)
    print(time.time() - start_time)



