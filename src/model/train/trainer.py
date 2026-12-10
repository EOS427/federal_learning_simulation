"""
annotations are written by workbuddy

训练调度器（Trainer）——把“数据、模型、优化器”串起来的总指挥
================================================================

本模块复刻自《深度学习进阶：自然语言处理》（俗称“鱼书”）中的训练器，
作用是在本联邦学习项目里对本地模型进行监督式训练。它自己**不包含**
任何网络结构，也**不包含**任何优化算法：模型决定“怎么算”，优化器
决定“怎么改参数”，而 Trainer 决定“什么时候算、按什么顺序算、算完
之后记什么”。

一、核心原理：三步循环
----------------------
训练一个神经网络，本质上就是不断重复下面三件事：

1. 前向传播（forward）：把一批输入 x 和正确答案 t 交给模型，模型
   给出预测并和答案对比，算出一个“错得有多离谱”的数字，即损失 loss。
2. 反向传播（backward）：把损失沿网络反向传递，算出每个参数应该
   朝哪个方向、以多大幅度调整，这些方向和幅度就是“梯度 grads”。
3. 参数更新（optimizer.update）：优化器拿着梯度去修改参数，让模型
   下一次预测得更准一点。

这三步合起来叫“一次迭代（iteration）”。重复成千上万次，损失逐渐
下降，模型就训好了。Trainer 的 fit() 方法就是这三步的循环外壳。

二、内部逻辑：fit() 的两层结构
------------------------------
fit(x, t, ...) 接收到的是两个等长数组：x 是输入样本，t 是对应标签。
它内部按“轮（epoch）→ 批（iteration）”两层循环运转：

* 外层 for epoch：每一轮开始先用 numpy.random.permutation 把数据
  顺序打乱，避免模型学到样本排列的偏见。
* 内层 for iters：把打乱后的数据按 batch_size 切成一段段，每段
  调用一次模型 forward/backward，再经 remove_duplicate 合并共享
  参数的梯度、可选地 clip_grads 裁剪，最后交给优化器更新。
* 每累计 eval_interval 次迭代，把这段时间的平均损失打印出来并
  存进 self.loss_list，供 plot() 画曲线。

注意 max_iters = data_size // batch_size 用的是地板除，结尾凑不够
一个完整 batch 的样本会被直接丢弃，这是为了简化实现。

三、两个关键辅助函数
--------------------
* remove_duplicate(params, grads)：模型的同一个权重矩阵常常被多个
  层共用（例如 Word2Vec 里多个 Embedding 共用 W_in）。各层反向传播
  时会各自算出一份梯度，如果不合并就直接更新，同一个参数会被重复
  更新多次、且每次只用局部梯度，结果错误。本函数把指向同一对象的
  参数合并为一份、把对应梯度相加；也处理“两个矩阵互为转置”的
  权重绑定（weight tying）情形。
* clip_grads(grads, max_norm)：可选。把所有梯度拼成一个大向量量出
  整体长度（全局 L2 范数），若超过阈值就按比例整体缩小，防止梯度
  爆炸把参数一步甩飞。

四、调用关系
------------
本模块处在“模型 / 优化器 / 数据”三者的交汇处::

    外部脚本
       |
       v
    Trainer(model, optimizer)   <-- 本模块
       |         |
       |         +--> optimizer.update(params, grads)  （basis/optimizer.py）
       |              按 Momentum/AdaGrad/RMSprop/Adam 等策略原地改参数
       |
       +--> model.forward(batch_x, batch_t) / model.backward()
       |      模型由外部提供，须暴露 forward、backward、params、grads
       |      四个接口；params/grads 是列表且下标一一对应。
       |
       +--> remove_duplicate() / clip_grads()  （本模块内的辅助函数）
       |
       +--> numpy.random.permutation（打乱）、matplotlib.pyplot（画图）
       |
       +--> proc（来自 config.choose_proc）：数组后端，设计上应为
            numpy 或 cupy 模块，提供 sum/sqrt/all 等运算。

典型用法（见项目训练脚本）::

    optimizer = Adam()
    trainer = Trainer(model, optimizer)
    trainer.fit(contexts, targets, max_epoch, batch_size)
    trainer.plot()

五、需要留意的坑
----------------
* 被训练的模型必须自己维护 params / grads 列表。项目里的
  simple_model.SimpleModel 目前只保存了 layers，未向外暴露这两个
  列表，直接喂给本 Trainer 会触发 AttributeError，需由模型侧补齐。

"""

import numpy
import time
import matplotlib.pyplot as plt
from ...config.choose_proc import PROC
from ...model.basis.optimizer import Adam


class Trainer:
    """
    训练调度器：按 epoch / batch 驱动模型训练，并记录损失。

    由外部脚本用 ``Trainer(model, optimizer)`` 实例化，随后调用
    :meth:`fit` 开始训练、:meth:`plot` 查看损失曲线。本类不持有数据，
    数据只在 fit() 调用时临时传入。

    Attributes
    ----------
    model : object
        被训练的模型，需提供 forward(x, t)、backward() 方法以及
        params、grads 两个列表属性。
    optimizer : object
        优化器，需提供 update(params, grads) 方法。
    loss_list : list of float
        每次打印时记录的平均损失，按时间顺序排列。
    eval_interval : int or None
        每隔多少次迭代打印一次损失；None 表示不打印。
    current_epoch : int
        已经训练完成的轮数，从 0 开始计数。
    """

    def __init__(self, model, optimizer=Adam):
        """
        初始化训练器，只做登记和准备账本，不接触数据。

        Parameters
        ----------
        model : object
            被训练的模型实例，须实现 forward(x, t)、backward()，
            并以列表形式暴露 params（参数）与 grads（梯度）。
        optimizer : object
            优化器实例，须实现 update(params, grads)。
            优化器默认为Adam

        Notes
        -----
        eval_interval 初始为 None，要等 fit() 传入后才真正生效；
        current_epoch 从 0 开始，打印时加 1 显示成“第几轮”。
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_list = []
        self.eval_interval = None  # 打印频率
        self.current_epoch = 0  # 已完成训练数

    def fit(self,
            x,
            t,
            max_epoch=10,
            # batch_size=32,
            max_grad=None,
            eval_interval=None,
            global_params=None,
            mu=0.0):
        """
        执行完整训练流程：打乱数据、切批、前向、反向、更新、记录损失。

        对每一轮（epoch）先打乱数据，再把数据切成若干个大小为
        ``batch_size`` 的批次逐批训练。每批依次执行：

        1. ``model.forward(batch_x, batch_t)`` 计算损失；
        2. ``model.backward()`` 把梯度写入各层；
        3. :func:`remove_duplicate` 合并共享参数及其梯度；
        4. 【FedProx】若启用了近端项，把 μ·(w − w_global) 叠加到梯度上；
        5. 若 ``max_grad`` 不为 None，用 :func:`clip_grads` 裁剪梯度；
        6. ``optimizer.update(params, grads)`` 原地更新参数。

        每隔 ``eval_interval`` 次迭代，把这一段的平均损失打印出来并
        追加到 ``self.loss_list``。

        Parameters
        ----------
        x : array-like
            输入数据（在鱼书语境中是上下文 contexts），第 0 维为样本数。
        t : array-like
            与 x 一一对应的正确标签（targets），长度须与 x 相同。
        max_epoch : int, optional
            训练总轮数，默认 10。
        batch_size : int, optional
            每批样本数，默认 32。
        max_grad : float or None, optional
            全局梯度范数的上限；None（默认）表示不做梯度裁剪。
        eval_interval : int or None, optional
            每隔多少次迭代打印一次平均损失，默认 20；None 表示不打印。
        global_params : list of array-like or None, optional
            【FedProx 新增】服务器在本轮下发、需要“拉住”的全局参数列表，
            形状须与 ``model.params`` 逐项一致。为 None 时退化为普通 FedAvg。
        mu : float, optional
            【FedProx 新增】近端项强度系数 μ。μ=0 时完全等于 FedAvg；
            μ 越大，本地参数越被拉向 global_params。默认 0.0（不启用）。

        Returns
        -------
        None
            训练过程的信息通过 print 输出，平均损失存入 ``self.loss_list``。

        Notes
        -----
        ``max_iters = len(x) // batch_size`` 使用地板除，末尾不足一个
        batch 的样本会被丢弃。每轮开始都会重新打乱 x 和 t（用同一组
        索引，保证对应关系不变）。``total_loss`` 与 ``loss_count`` 只在
        打印时清零，因此一轮末尾不足 eval_interval 的部分会并入下一轮
        开头一起平均。

        FedProx 原理说明
        ----------------
        联邦学习中客户端数据是 Non-IID 的，纯本地训练会把各自参数推得
        离全局越来越远（client drift）。FedProx 在本地目标函数上加一个
        近端项：

            min_w  F_k(w) + (μ/2)·||w − w_global||²

        对 w 求梯度，就是在原梯度上多加一项 μ·(w − w_global)：

            ∇ = ∇F_k(w) + μ·(w − w_global)

        所以关键修改点就在这里——**在优化器更新之前**，把这一项直接加进
        grads。注意方向：它是往全局 w_global “拉”的恢复力，w 离全局越远，
        拉力越大；w 恰好等于全局时拉力为 0，不会干扰正常学习。
        """
        # x:contexts,t:targets
        from ...config.load_toml import load_tool#读取批大小
        batch_size=load_tool("MNIST").get("batch_size", ValueError("配置文件相关内容缺失"))

        #attention!!!
        # 【修改说明】数据来自 mnist_excluding 时是 NumPy 数组，而模型参数在
        # GPU 环境下是 CuPy 数组。把 NumPy 直接喂给 CuPy 做矩阵乘会报
        # “Implicit conversion to a NumPy array is not allowed”。
        # 这里统一用后端 PROC（本机是 cupy）把输入搬到同一后端，保证前后端一致。
        x = PROC.asarray(x)
        t = PROC.asarray(t)

        data_size = len(x)  # 计算参与计算上下文数量
        max_iters = data_size // batch_size  # 计算迭代次数，地板除忽略多余数据
        self.eval_interval = eval_interval  # 记录损失的设定间隔
        model, optimizer = self.model, self.optimizer
        total_loss = 0
        loss_count = 0

        start_time = time.time()  # 开始时间戳
        for epoch in range(max_epoch):  # 训练轮数控制
            # 打乱
            idx = PROC.asarray(numpy.random.permutation(data_size))
            # 创建0-len(x)-1的np数组，随机打乱
            # 每次训练前打乱次序
            x = x[idx]
            t = t[idx]

            for iters in range(max_iters):
                batch_x = x[iters * batch_size:(iters + 1) * batch_size]
                batch_t = t[iters * batch_size:(iters + 1) * batch_size]
                # 每次迭代从左往右取一批数据

                # 计算梯度，更新参数
                loss = model.forward(batch_x, batch_t)
                model.backward()
                params, grads = remove_duplicate(model.params, model.grads)  # 对于重复使用的权重，将共享的权重整合为1个

                # 【FedProx 核心修改】把近端项 μ·(w − w_global) 叠加到梯度上。
                # 这一步必须放在 optimizer.update 之前、且针对每个参数逐个做；
                # 之所以不用 params[i] 直接改，而是改 grads[i]，是因为优化器
                # （Adam/Momentum 等）只读 grads 来决定每一步怎么走——
                # 把恢复力伪装成“额外梯度”，就能自动兼容所有优化器，
                # 无需为每种优化器单独写 FedProx 版本。
                if mu > 0 and global_params is not None:
                    for i in range(len(params)):
                        grads[i] = grads[i] + mu * (params[i] - global_params[i])

                if max_grad is not None:  # 梯度裁剪，避免梯度过大，保持训练稳定
                    clip_grads(grads, max_grad)

                optimizer.update(params, grads)  # 更新数据
                total_loss += loss  # 累加损失，用于计算平均值
                loss_count += 1  # 损失计算次数

                # 评价
                if (eval_interval is not None) and (iters % eval_interval) == 0:  # 迭代至记录周期
                    avg_loss = total_loss / loss_count  # 平均损失
                    elapsed_time = time.time() - start_time  # 计算开始到现在累计时间
                    print('| epoch %d |  iter %d / %d | time %d[s] | loss %.2f'
                          % (self.current_epoch + 1, iters + 1, max_iters, elapsed_time, avg_loss))
                    self.loss_list.append(float(avg_loss))  # 损失列表添加平均损失
                    total_loss, loss_count = 0, 0  # 每周期归零

            self.current_epoch += 1  # 训练数+1

    def plot(self, ylim=None):
        """
        把 fit() 期间记录的损失绘制成折线图。

        Parameters
        ----------
        ylim : tuple of float or None, optional
            纵轴范围，如 ``(0, 5)``；None（默认）表示自动缩放。

        Returns
        -------
        None
            调用 matplotlib 显示图像。

        Notes
        -----
        横轴是“第几次记录”而非迭代次数本身，故标签写成
        ``iterations (x{eval_interval})``：相邻两点相隔 eval_interval 次迭代。
        """
        x = numpy.arange(len(self.loss_list))  # 注意plt要求使用np数组作为参数
        if ylim is not None:
            plt.ylim(*ylim)
        plt.plot(x, self.loss_list, label='train')
        plt.xlabel('iterations (x' + str(self.eval_interval) + ')')
        plt.ylabel('loss')
        plt.show()


def remove_duplicate(params, grads):
    """
    把参数列表中重复（共享）的权重合并为一份，并累加其梯度。

    模型常让多个层共用同一个权重对象（如多个 Embedding 共用 W_in）。
    反向传播后这些层各自持有一份梯度；若直接更新，同一参数会被多次
    更新且每次只用了局部梯度。本函数先把 params/grads 浅拷贝，再反复
    两两扫描：

    * 若 ``params[i] is params[j]``（同一对象），把 grads[j] 加到
      grads[i]，并删除第 j 项；
    * 若两个二维矩阵互为转置且逐元素相等（权重绑定 weight tying），
      把 ``grads[j].T`` 加到 grads[i]，并删除第 j 项。

    每合并一处就跳出内层循环、从头重新扫描，直到某一整轮没有发现
    重复为止，因此能处理同一参数出现任意多次的情况。

    Parameters
    ----------
    params : list of array-like
        参数列表，元素通常是二维的 numpy/cupy 数组。
    grads : list of array-like
        与 params 一一对应的梯度列表。

    Returns
    -------
    params : list of array-like
        去重后的参数列表（浅拷贝，数组对象本身与原列表共享）。
    grads : list of array-like
        合并梯度后的列表，与返回的 params 下标一一对应。

    Notes
    -----
    开头 ``params[:]`` / ``grads[:]`` 是浅拷贝：不会改动模型持有的原
    列表，但列表里的数组仍是同一批对象，所以 ``grads[i] += grads[j]``
    会原地修改数组内容，优化器能拿到合并后的梯度。判断转置共享时用到
    ``proc.all``，要求后端变量提供该逐元素比较接口。
    """
    # 将参数列表中重复的权重整合为1个，
    # 加上与该权重对应的梯度

    params, grads = params[:], grads[:]  # copy列表

    while True:
        find_flg = False
        L = len(params)

        for i in range(0, L - 1):
            for j in range(i + 1, L):

                # 在共享权重的情况下
                if params[i] is params[j]:  # 是否为相同对象
                    grads[i] += grads[j]  # 加上梯度
                    find_flg = True
                    params.pop(j)
                    grads.pop(j)  # 同时剔除重复参数和梯度

                # 在作为转置矩阵共享权重的情况下（weight tying）
                elif (params[i].ndim == 2
                      and params[j].ndim == 2
                      and params[i].T.shape == params[j].shape
                      and PROC.all(params[i].T == params[j])):  # 对于两个二维参数矩阵通过转置关系共享权重的情况

                    grads[i] += grads[j].T
                    find_flg = True
                    params.pop(j)
                    grads.pop(j)

                if find_flg: break
            if find_flg: break

        if not find_flg: break

    return params, grads


def clip_grads(grads, max_norm):
    """
    全局范数裁剪：梯度整体过长时按同一比例缩小，防止梯度爆炸。

    把所有梯度元素的平方求和再开方，得到这些梯度拼成一个大向量后的
    长度（全局 L2 范数）。若该长度超过 ``max_norm``，就令
    ``rate = max_norm / (total_norm + 1e-6)``（此时 rate < 1），把每个
    梯度原地乘以 rate；长度未超阈值则什么都不做。

    Parameters
    ----------
    grads : list of array-like
        梯度列表，元素为 numpy/cupy 数组；会被原地修改。
    max_norm : float
        全局梯度范数允许的最大值，必须为正数。

    Returns
    -------
    None
        直接原地修改 grads 中的数组。

    Notes
    -----
    这是“全局”裁剪而非逐参数裁剪：先汇总所有梯度的总长度，再对全部
    梯度使用同一个缩放比例，因此梯度的方向不变，只是整体步子变小。
    分母的 1e-6 是为避免除零。本函数只在 fit() 的 ``max_grad`` 不为
    None 时被调用。
    """
    # 全局范数裁剪
    # 计算所有梯度拼在一起后的总长度，也就是全局 L2 范数；如果这个总长度超过 max_norm，就把所有梯度按同一个比例缩小。
    total_norm = 0
    for grad in grads:
        total_norm += PROC.sum(grad ** 2)
    total_norm = PROC.sqrt(total_norm)

    rate = max_norm / (total_norm + 1e-6)
    if rate < 1:
        for grad in grads:
            grad *= rate
