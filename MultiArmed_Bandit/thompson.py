"""
汤普森采样法：根据以往拉杆的奖励情况动态维护当前拉杆的奖励概率分布
老虎机的奖励为01，所以使用Beta二项分布 ~ Beta(win+1, loss+1)
"""
import numpy as np

from solver import Solver
from bandit import BernouliBandit

class ThompsonSampling(Solver):
    def __init__(self, bandit: BernouliBandit):
        super().__init__(bandit)

        # 初始值设为1，避免概率极端变化
        self._a = np.ones(self.bandit.k)
        self._b = np.ones(self.bandit.k)

    def run_one_step(self):
        # 采样
        samples = np.random.beta(self._a, self._b)
        k = np.argmax(samples)
        r = self.bandit.step(k)

        # 参数更新
        self._a += r
        self._b += (1 - r)

        return k