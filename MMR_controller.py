
from typing import Dict, List, Optional, Any, Union
import numpy as np
import logging
from class_model import SearchRequest




# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(filename)s-%(name)s-L%(lineno)d | %(message)s'
)
logger = logging.getLogger(__name__)
class SimpleMMRController:
    """简化版MMR控制器"""

    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度"""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0

        try:
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)

            if norm1 == 0 or norm2 == 0:
                return 0.0

            return dot_product / (norm1 * norm2)
        except:
            return 0.0

    @staticmethod
    def should_apply_mmr(request_data: SearchRequest) -> bool:
        """
        判断是否应该应用MMR算法

        条件：只有query或者有query、lease_term、租金相关条件
        说明过滤条件很少，需要平衡准确性和多样性
        """
        if not request_data.request_param.query:
            return False

        filter_data = request_data.request_param.filter
        if not filter_data:
            # 只有query，没有filter
            return True

        # 检查是否只有"简单"过滤条件
        simple_conditions = False
        if filter_data or (filter_data.lease_term or
                filter_data.min_day_rent_amount is not None or
                filter_data.max_day_rent_amount is not None or
                filter_data.min_total_rent_amount is not None or
                filter_data.max_total_rent_amount is not None):
            simple_conditions = True

        # 检查是否有"复杂"过滤条件（如果有就不应用MMR）
        complex_conditions = False
        if (filter_data.brand_name or
                filter_data.type_name or
                filter_data.newness_degree or
                filter_data.model_name):
            complex_conditions = True

        # 如果有简单条件但没有复杂条件，就应用MMR
        return simple_conditions and not complex_conditions

    @staticmethod
    def apply_mmr_reranking(
            items: List[Dict[str, Any]],
            query_vector: List[float],
            final_k: int,
            lambda_param: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        应用简化的MMR算法

        Args:
            items: 商品列表，每个商品需要包含'vector'字段
            query_vector: 查询向量
            final_k: 最终返回数量
            lambda_param: MMR平衡参数（0.7=70%相关性，30%多样性）

        Returns:
            重排后的商品列表
        """
        if len(items) <= final_k:
            return items

        logger.info(f"应用MMR重排: λ={lambda_param}, 原始数量={len(items)}, 目标数量={final_k}")

        # 1. 准备数据，确保每个商品都有向量
        processed_items = []
        for idx, item in enumerate(items):
            vector = item.get('vector', [])
            if not vector:
                # 如果没有向量，跳过这个商品
                continue

            # 计算与查询的相似度
            similarity = SimpleMMRController.cosine_similarity(query_vector, vector)

            processed_items.append({
                'original_index': idx,
                'data': item,
                'vector': vector,
                'query_similarity': similarity
            })

        if len(processed_items) <= final_k:
            return items[:final_k]

        # 2. MMR算法
        selected = []
        remaining = processed_items.copy()

        # 选择第一个：最相关的
        first_item = max(remaining, key=lambda x: x['query_similarity'])
        selected.append(first_item)
        remaining.remove(first_item)

        # 选择剩余的商品
        while len(selected) < final_k and remaining:
            best_score = -float('inf')
            best_item = None

            for item in remaining:
                # 计算与已选商品的最大相似度
                max_sim_to_selected = 0.0
                for s in selected:
                    sim = SimpleMMRController.cosine_similarity(item['vector'], s['vector'])
                    max_sim_to_selected = max(max_sim_to_selected, sim)

                # MMR分数 = λ * 相关性 - (1-λ) * 相似度
                mmr_score = (lambda_param * item['query_similarity'] -
                             (1 - lambda_param) * max_sim_to_selected)

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_item = item

            if best_item:
                selected.append(best_item)
                remaining.remove(best_item)
            else:
                break

        # 3. 返回重排后的数据
        result = [item['data'] for item in selected]
        logger.info(f"MMR重排完成: 从{len(processed_items)}个商品中选择{len(result)}个")
        return result