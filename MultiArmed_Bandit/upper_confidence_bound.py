"""
上置信度算法核心在于，将选择函数（即选择拉杆的方法）拆解为两个部分
1. 和greedy相同的平均奖励估值，即r
2. 不确定性度量：霍夫丁不等式的推导，次数越少的不确定性值越大
"""

import numpy as np
from bandit import BernouliBandit
from solver import Solver

class UCB(Solver):
    def __init__(self, bandit: BernouliBandit, coef, init_prob=1.0):
        """
        :param coef: 调节探索能力的常数
        """
        super().__init__(bandit)

        self.total_count = 0
        self.estimates = np.array([init_prob] * self.bandit.k)
        self.coef = coef

    def run_one_step(self):
        self.total_count += 1
        ucb = self.estimates + self.coef * np.sqrt(np.log(self.total_count) / (2 * (self.counts + 1)))
        k = np.argmax(ucb)
        r = self.bandit.step(k)
        self.estimates[k] += 1 / (self.counts[k] + 1) * (r - self.estimates[k])

        return k