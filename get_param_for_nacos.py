import nacos
import json
import logging
import os
from typing import Optional, Dict, Any
import sys



log_format = "%(asctime)s %(levelname)s %(filename)s-L%(lineno)d | %(message)s"
logging.basicConfig(stream=sys.stdout, format=log_format, level=logging.INFO)
_logger = logging.getLogger(__name__)
_logger.info("商品知识库v1.0获取nacos配置")



class NacosConfigManager:
    def __init__(
            self,
            server_addr: str,
            namespace: str,
            data_id: str,
            group: str = "DEFAULT_GROUP",
            username: Optional[str] = None,
            password: Optional[str] = None,
            timeout: int = 5
    ):
        """
        初始化Nacos配置管理器(非实时)

        :param server_addr: Nacos服务器地址
        :param namespace: 命名空间ID
        :param data_id: 配置Data ID
        :param group: 配置分组，默认为DEFAULT_GROUP
        :param username: Nacos用户名
        :param password: Nacos密码
        :param timeout: 请求超时时间(秒)
        """
        self.server_addr = server_addr
        self.namespace = namespace
        self.data_id = data_id
        self.group = group
        self.username = username or os.getenv("NACOS_USERNAME")
        self.password = password or os.getenv("NACOS_PASSWORD")
        self.timeout = timeout
        self.config = {}

        # 初始化并加载配置
        self._init_client()
        self._load_config()

    def _init_client(self):
        """初始化Nacos客户端"""
        try:
            auth_params = {}
            if self.username and self.password:
                auth_params = {
                    'username': self.username,
                    'password': self.password
                }
                _logger.info(f"Nacos客户端使用认证, 环境: {self.namespace}")
            else:
                _logger.warning(f"Nacos客户端未使用认证, 环境: {self.namespace}")

            self.client = nacos.NacosClient(
                self.server_addr,
                namespace=self.namespace,
                **auth_params
            )
        except Exception as e:
            error_msg = f"初始化Nacos客户端失败: {str(e)}"
            _logger.error(error_msg)
            self._send_alert(error_msg)
            raise

    def _load_config(self):
        """从Nacos加载配置(只加载一次)"""
        try:
            config_str = self.client.get_config(self.data_id, self.group)
            self.config = json.loads(config_str)
            _logger.info(f"成功加载Nacos配置, 环境: {self.namespace}, DataID: {self.data_id}")
        except json.JSONDecodeError as e:
            error_msg = f"配置JSON解析失败: {str(e)}"
            _logger.error(error_msg)
            self.config = {}
        except Exception as e:
            error_msg = f"从Nacos加载配置失败: {str(e)}, 环境: {self.namespace}"
            _logger.error(error_msg)


    def get_config(self) -> Dict[str, Any]:
        """获取当前配置"""
        return self.config
    def get_redis_config(self) -> Dict[str, Any]:
        return {
            "host": self.config.get("redis").get("host"),
            "port": int(self.config.get("redis").get("port")),
            "password": self.config.get("redis").get("password"),
            "db": int(self.config.get("redis").get("db")),
            "max_connections": int(self.config.get("redis").get("max_connections")),
            "decode_responses": True
        }

    def get_mysql_config(self) -> Dict[str, Any]:
        return {
            "host": self.config.get("mysql").get("host"),
            "port": int(self.config.get("mysql").get("port")),
            "user": self.config.get("mysql").get("user"),
            "password": self.config.get("mysql").get("password"),
            "database": self.config.get("mysql").get("database"),
            "charset": self.config.get("mysql").get("charset")
        }
    def get_mysql_poll_config(self) -> Dict[str, Any]:
        return {
            "maxconnections": int(self.config.get("mysql").get("max_connections")),
            "mincached": int(self.config.get("mysql").get("min_cached")),
        }
    def get_server_config(self) -> Dict[str, Any]:
        return {
            "host": self.config.get("server").get("host"),
            "port": int(self.config.get("server").get("port")),
            "workers": int(self.config.get("server").get("workers")),
            "reload": self.config.get("server").get("reload"),
            "webhook": self.config.get("server").get("webhook"),
            "secret": self.config.get("server").get("secret")
        }
    def get_simulation_config(self) -> Dict[str, Any]:
        return {
            "simulation_url": self.config.get("simulation").get("simulation_url"),
        }
    def get_knowledge_store_config(self) -> Dict[str, Any]:
        return {
            "host": self.config.get("knowledge_store").get("host"),
            "table_name": self.config.get("knowledge_store").get("table_name"),
            "is_debug": self.config.get("knowledge_store").get("is_debug"),
            "mmr_top": self.config.get("knowledge_store").get("mmr_top"),
            "mmr_lambda": self.config.get("knowledge_store").get("mmr_lambda"),
        }


# 使用示例
# if __name__ == "__main__":
env = os.getenv("APP_ENV", default="fat")
# env = "dev2"
# env = "prod"
try:
    if env == "prod":
        # 初始化配置管理器(只获取一次配置)
        config_manager = NacosConfigManager(
            server_addr="172.20.100.6:80",
            namespace = "3c9e667b-ad8a-4b66-86b4-98e85a6fdc72",
            data_id = f"big_data_knowledge_store_pro",
            group = "DEFAULT_GROUP",
            username="bigdata_user",
            password="HWtHP9Q98KR7X0ce"
        )
        # 获取并使用配置
        config = config_manager.get_config()
    elif env == "simu":
        config_manager = NacosConfigManager(
            server_addr="172.20.100.6:80",
            namespace="3c9e667b-ad8a-4b66-86b4-98e85a6fdc72",
            data_id="big_data_knowledge_store_simu",
            group="DEFAULT_GROUP",
            username="bigdata_user",
            password="HWtHP9Q98KR7X0ce"
        )
        # 获取并使用配置
        config = config_manager.get_config()
    else:
        # 初始化配置管理器(只获取一次配置)
        config_manager = NacosConfigManager(
            server_addr="nacos-new.azj-middleware.svc.cluster.azj:8848",
            namespace=f"{env}",
            data_id=f"big_data_knowledge_store_{env}",
            group="DEFAULT_GROUP",
            username="huangsongjun",
            password="Changeme@123"
        )
        # 获取并使用配置
        config = config_manager.get_config()
    db_config = config.get("mysql")
    _logger.info(f"\n数据库配置: host={db_config.get('host')}, port={db_config.get('port')},当前的环境是:{env}")
    # _logger.info(config_manager.get_redis_config())

except Exception as e:
    exit(1)