"""
优化器要求层级对参数和梯度使用普通列表分别保存
特别注意，对于传入优化器的参数何梯度必须在相同下标下一一对应才能正确更新
"""


from ...config.choose_proc import PROC


class Momentum:
    """
    MomenTum优化器

    """

    def __init__(self,learning_rate=0.01,momentum=0.9):
        """
        初始化

        Parameters
        ----------
        learning_rate:float,学习率，默认0.01
        momentum:float,过去速度的权重，默认0.9
        """

        self.lr=learning_rate
        self.momentum=momentum
        self.v=None


    def update(self,params,grads):
        """
        更新参数

        Parameters
        ----------
        params：一维普通列表，内为若干二维PROC数组，被处理层的参数
        grads：一维普通列表，内为若干二维PROC数组，被处理层的梯度
        """

        if self.v is None:#如果是首次计算进行初始化，初始速度为零
            self.v = []  # 速度
            for param in params:  # 速度初始化，形状与参数一致
                self.v.append(PROC.zeros_like(param, dtype=float))

        for idx in range(len(params)):#参数与梯度一一对应，根据公式对每个参数进行更新
            self.v[idx]=self.v[idx]*self.momentum-self.lr*grads[idx]
            params[idx]+=self.v[idx]



class AdaGrad:
    """
    AdaGrad优化器
    """

    def __init__(self, learning_rate=0.01):
        """
        初始化

        Parameters
        ----------
        learning_rate:float,学习率，默认0.01
        """
        self.lr = learning_rate
        self.h = None

    def update(self, params, grads):
        """
        参数更新

        Parameters
        ----------
        params：一维普通列表，内为若干二维PROC数组，被处理层的参数
        grads：一维普通列表，内为若干二维PROC数组，被处理层的梯度
        """
        if self.h is None:
            self.h = [PROC.zeros_like(param) for param in params]
        for i in range(len(params)):
            self.h[i] += grads[i] * grads[i]                             # 第 73 行：累积梯度平方
            params[i] -= self.lr * grads[i] / (PROC.sqrt(self.h[i]) + 1e-7)




class RMSprop:
    """
    RMSprop优化器
    """
    def __init__(self, learning_rate=0.01, decay_rate=0.99):
        """

        Parameters
        ----------
        learning_rate：float，学习率，默认0.01
        decay_rate：float，衰减率，默认0.99
        """
        self.lr = learning_rate
        self.decay_rate = decay_rate
        self.h = None


    def update(self, params, grads):
        """
        参数更新

        Parameters
        ----------
        params：一维普通列表，内为若干二维PROC数组，被处理层的参数
        grads：一维普通列表，内为若干二维PROC数组，被处理层的梯度
        """

        if self.h is None:
            self.h = [PROC.zeros_like(param) for param in params]
        for i in range(len(params)):
            self.h[i] *= self.decay_rate#旧记忆打折
            self.h[i] += (1 - self.decay_rate) * grads[i] * grads[i]#掺入新梯度平方
            params[i] -= self.lr * grads[i] / (PROC.sqrt(self.h[i]) + 1e-7)




class Adam:
    """
    Adam优化器
    """

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999):
        """
        初始化

        Parameters
        ----------
        learning_rate：学习率
        beta1：一次momentum系数
        beta2：二次momentum系数
        """

        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.iter = 0#全局步数计数器
        self.m = None#一阶矩（动量）
        self.v = None#二阶矩（梯度尺度）


    def update(self, params, grads):
        """
        参数更新

        Parameters
        ----------
        params：一维普通列表，内为若干二维PROC数组，被处理层的参数
        grads：一维普通列表，内为若干二维PROC数组，被处理层的梯度
        """

        if self.m is None:                                  # 第 111 行
            self.m, self.v = [], []
            for param in params:
                self.m.append(PROC.zeros_like(param))        # 第 114 行
                self.v.append(PROC.zeros_like(param))        # 第 115 行

        self.iter += 1                                      # 第 117 行
        lr_t = self.lr * PROC.sqrt(1.0 - self.beta2**self.iter) / (1.0 - self.beta1**self.iter)   # 第 118 行

        for i in range(len(params)):
            self.m[i] += (1 - self.beta1) * (grads[i] - self.m[i])          # 第 121 行
            self.v[i] += (1 - self.beta2) * (grads[i]**2 - self.v[i])       # 第 122 行
            params[i] -= lr_t * self.m[i] / (PROC.sqrt(self.v[i]) + 1e-7)   # 第 124 行
