"""
实现多臂老虎机机器
"""

import numpy as np


class BernouliBandit:
    def __init__(self, k):
        # k为老虎机的拉杆数量
        self.probs = np.random.uniform(size=k)
        self.best_idx = np.argmax(self.probs)       # 获奖概率最大的拉杆
        self.best_prob = self.probs[self.best_idx]
        self.k = k

    def step(self, k):
        # 选中索引为k的拉杆判断是否中奖
        if np.random.rand() < self.probs[k]:
            return 1
        else:
            return 0