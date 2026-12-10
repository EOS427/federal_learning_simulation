"""
注意，层级参数与梯度均为普通列表和PROC数组的嵌套，统一数据形式
"""


from ...config.choose_proc import PROC
from .activation_function import softmax
from .loss_function import cross_entropy_error
from abc import ABC, abstractmethod



class BaseLayer(ABC):
    """
    基本层级接口
    """

    def __init__(self,params,grads):
        """
        初始化

        Parameters
        ----------
        params：list，参数列表
        grads：list，梯度列表
        """

        self.params=params
        self.grads=grads


    @staticmethod
    def _ensure_2d(x):
        """
        维度保险：把一维输入统一提升为二维 (1, -1)。

        注意：reshape 可能返回新数组，所以必须把结果赋值回去。
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return x


    @abstractmethod
    def forward(self, *args, **kwargs):
        """
        向前传播

        Parameters
        ----------
        input:二维PROC数组，输入数据

        Returns
        -------
        视情况返回该层分数或损失
        """
        ...


    @abstractmethod
    def backward(self, *args, **kwargs):
        """
        向后传播

        Returns
        -------
        返回向后传播的梯度
        """
        ...




class Affine(BaseLayer):
    """
    全连接层
    """

    def __init__(self,input_size,output_size):
        """
        初始化

        Parameters
        ----------

        input_size：int，输入数据长度/第二维大小

        output_size：int，输出数据长度/第二维大小
        """

        I=input_size
        O=output_size

        self.x=None
        # 【修改说明】原实现用标准正态 randn 直接初始化权重，在 MNIST 这种
        # 784 维输入下，每个 logit 的方差约为 784，输出幅度可达 ±28；经过
        # softmax 后概率被推到 0/1 两端（饱和），损失卡死在 ~16（≈ln(1e7)），
        # 反向梯度几乎为 0，模型完全学不动。这里按《深度学习入门》的惯例
        # 乘以 0.01 做小初始化，把初始 logit 幅度压到合理范围，训练才能收敛。
        W=PROC.random.randn(I,O).astype(PROC.float32)*0.01#小随机初始化参数
        b=PROC.zeros((1,O),dtype=PROC.float32)#偏置初始化为0

        params=[W,b]#保存参数、梯度
        grads=[PROC.zeros_like(W),PROC.zeros_like(b)]#梯度初始化为零

        super().__init__(params,grads)


    def forward(self,input):
        """
        向前传播

        Parameters
        ----------
        input：二维PROC数组，输入数据

        Returns
        -------
        output:二维PROC矩阵，输出数据

        """

        input=self._ensure_2d(input)

        self.x=input#保存输入用于求梯度

        W,b=self.params#导入参数
        output=PROC.dot(input,W)+b

        return output



    def backward(self,dout):
        """
        向后传播

        Parameters
        ----------
        dout：二维PROC数组，上游梯度数组

        Returns
        -------
        dx:二维PROC数组,向下游传递的梯度数组
        """
        if dout.ndim==1:#保险：改一维为二维
            dout=dout.reshape(1,-1)#-1:内置维度自动推理

        W=self.params[0]
        dW=PROC.dot(self.x.T,dout)

        # 【修改说明】原代码写的是 .resize(1,-1)，但 numpy 的 ndarray.resize 是
        # “原地改变数组形状”且返回值恒为 None；cupy 的 ndarray 干脆没有 resize 方法。
        # 因此原写法在 GPU(cupy) 后端会直接抛 AttributeError，训练根本走不到这一步。
        # 这里改用 reshape：它返回一个“形状变了但共享数据”的新数组视图，不修改原数组。
        #
        # 偏置梯度 db：dout 形状 (N,O)，沿批次维求和得到 (O,)，
        # 必须还原成 (1,O) 才能和 b 的 (1,O) 形状对齐，故 reshape(1,-1)。
        db=PROC.sum(dout,axis=0).reshape(1,-1)

        # 输入梯度 dx：dout (N,O) 与 W.T (O,H) 相乘本来就得到 (N,H)，
        # 已经是标准的二维形状，不需要再 reshape；若强行 reshape(1,-1) 反而会把
        # 批次维压扁成 (1, N*H)，导致上一层把样本当成特征、梯度彻底错位。
        # 仅当它意外退化成一维时才补一次提升，保证二维约定不被破坏。
        dx=PROC.dot(dout,W.T)
        if dx.ndim==1:
            dx=dx.reshape(1,-1)

        self.grads[0][...]=dW
        self.grads[1][...]=db#保存梯度

        return dx



class SoftmaxWithLoss(BaseLayer):
    """
    softmax加损失计算整合层

    出于硬件负担考虑，正确解标签默认使用索引形式
    """

    def __init__(self):
        """
        初始化

        Parameters
        ----------
        self.score:二维PROC数组，储存输入数据
        self.tag:二维PROC数组，储存正确解标签

        """
        super().__init__([],[])#无参数和梯度但要对齐接口，设为空列表

        self.score = None
        self.tag = None

    def forward(self,input,tag,is_one_hot=False):

        """
        向前传播

        Parameters
        ----------
        input：二维PROC数组，输入数据
        tag：二维PROC数组，正确解标签
        is_one_hot：bool，是否为one_hot形式标志

        Returns
        -------

        """
        input=self._ensure_2d(input)

        # 【修改说明】原代码在“没有标签”时直接 return self.score，但此时
        # self.score 还没被赋值（上一行才刚准备算），结果返回 None，推理阶段
        # 一调用就报 'NoneType' object has no attribute 'argmax'。
        # 正确顺序：先算出 softmax 分数，再决定返回分数还是返回损失。
        self.score=softmax(input)

        if tag is None:# 如果没有传 tag（比如只在推理阶段），就返回已算好的分数
            return self.score

        self.tag=tag.copy()#PROC数组的 .copy() 会完整复制底层数据缓冲区，新数组和原数组完全不共享数据
        loss=cross_entropy_error(self.score,tag,is_one_hot)

        return loss

    def backward(self,dout=1,is_one_hot=False):#作为最后一环默认输入梯度为1
        """
        反向传播

        为方便使用已知梯度公式直接计算得输入梯度

        Parameters
        ----------
        dout:float，初始梯度默认为零
        is_one_hot：bool，是否为one_hot形式标志

        Returns
        -------
        dx:二维PROC数组,输入数据梯度

        """

        # 【修正】batch_size 原先只在 else 分支里定义，一旦调用方传 is_one_hot=True，
        # 下面 dx/=batch_size 会 NameError。两种标签形式的批大小算法一致，提到分支外统一取。
        batch_size = self.tag.shape[0]
        if is_one_hot:
            dx=self.score-self.tag
        else:#正确解标签为索引形式时的处理方式
            # 【修改说明】原写法 dx = self.score[arange, tag] - 1 只挑出了“正确类”那一列，
            # 得到一维 (N,)，形状与上游 Affine 期望的 (N,O) 不符，反向时会报
            # “Axis dimension mismatch”。softmax+交叉熵的正确梯度是：
            # 每个样本在正确类别处减 1，其余保持不变，形状仍为 (N,O)。
            # 这里先把 score 复制一份，再在正确类下标处 -1，保证形状与维度都对。
            dx=self.score.copy()
            dx[PROC.arange(batch_size),self.tag]-=1

        dx*=dout
        dx/=batch_size#取平均的本质是让“batch 大小”这个工程选择尽量不影响优化问题的尺度和超参数的语义
                      #它不是数学必需，但让训练更稳定、更省心
                      # 因此成为绝大多数实现（包括书中这个 SoftmaxWithLoss）的默认做法（deep seek）
        return dx






