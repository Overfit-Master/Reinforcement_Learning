"""
贪心算法：每次都选择期望奖励最大的函数
问题：缺少探索，所以需要增加探索策略
优化：以一定概率选取随机拉杆进行
"""

import numpy as np
from solver import Solver
from bandit import BernouliBandit

class EpsilonGreedy(Solver):
    def __init__(self, bandit: BernouliBandit, epsilon=0.01, init_prob=1.0):
        """
        :param bandit: 多臂老虎机类
        :param epsilon: 随机采样概率
        :param init_prob: 初始权重，避免当全部权重初始为0时，遇到一个不为0的拉杆则一直拉此拉杆
        """
        super(EpsilonGreedy, self).__init__(bandit)

        self.epsilon = epsilon
        self.estimates = np.array([init_prob] * self.bandit.k)

    def run_one_step(self):
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.bandit.k)
        else:
            k = np.argmax(self.estimates)

        r = self.bandit.step(k)
        self.estimates[k] += 1 / (self.counts[k] + 1) * (r - self.estimates[k])
        return k


"""
在上述算法中，regret的总和在一直上涨，原因是epsilon值保持不变，所以regret会一直累加
优化：epsilon衰减
"""

class DecayingEpsilonGreedy(Solver):
    def __init__(self, bandit: BernouliBandit, init_prob=1.0):
        super(DecayingEpsilonGreedy, self).__init__(bandit)

        self.estimates = np.array([init_prob] * self.bandit.k)
        self.total_count = 0

    def run_one_step(self):
        self.total_count += 1
        # 随着轮次的上升，随机选择的概率下降
        if np.random.random() < 1 / self.total_count:
            k = np.random.randint(0, self.bandit.k)
        else:
            k = np.argmax(self.estimates)

        r = self.bandit.step(k)
        self.estimates[k] += 1 / (self.counts[k] + 1) * (r - self.estimates[k])

        return k