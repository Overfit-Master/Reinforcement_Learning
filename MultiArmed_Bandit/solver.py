"""
解决多臂老虎机的基础框架
"""

import numpy as np
from bandit import BernouliBandit

class Solver:
    def __init__(self, bandit: BernouliBandit):
        self.bandit = bandit
        self.counts = np.zeros(self.bandit.k)   # 创建长度为 k 的 numpy 数组统计每个拉杆的拉动次数
        self.regret = 0     # 累计懊悔值
        self.actions = []
        self.regrets = []

    def update_regret(self, k):
        """
        :param k: 拉杆索引

        懊悔值为当前选中拉杆的获奖概率和最佳拉杆的获奖概率之差
        """

        self.regret += self.bandit.best_prob - self.bandit.probs[k]
        self.regrets.append(self.regret)

    def run_one_step(self):
        # 根据相应策略进行拉杆选择
        # 此处基本框架先空着

        raise NotImplementedError

    def run(self, num_steps):
        for _ in range(num_steps):
            k = self.run_one_step()
            self.counts[k] += 1
            self.actions.append(k)
            self.update_regret(k)