# -*- coding: utf-8 -*-
"""
联邦通信管理器（FedAvg / FedProx 的调度中枢）
==================================================

本模块把“服务器”和“客户端”串成一轮完整的联邦训练：
    选客户端 -> 下发全局参数 -> 本地训练(FedProx) -> 回传参数 -> 加权聚合(FedAvg)

本文件相对原始版本做了较大修正，核心改动点都在代码里以
“【修改说明】”标注，下面先给出总览，方便对照阅读：

1. 导入路径：原来 ``from common.Non_LLD_simulate import ...`` 缺了相对导入的
   ``..``，作为包内模块运行时会 ModuleNotFoundError，改为
   ``from ..common.Non_LLD_simulate import ...``。

2. 保留字冲突：原来 FedProx 里写 ``for local, global in ...``，
   ``global`` 是 Python 保留字，直接导致 SyntaxError、整个文件无法导入；
   改为 ``global_param``。

3. 配置键：``load_tool("organization").get("organization")`` 取不到值，
   真正的键是 ``punish``，改为 ``.get("punish", 0.01)``。

4. 近端项位置：FedProx 的近端项应该作用在“客户端本地训练的梯度”上，
   而不是上传后对参数做一次后处理。这块逻辑已下沉到
   ``Trainer.fit(global_params=..., mu=...)``，本文件只负责把
   global_params 和 mu 下发下去。

5. 参数结构：模型参数是扁平数组列表，FedAvg 要逐项按权重加权求和，
   并展平成 ``[array, array, ...]`` 返回，而不是原来的 ``[global_W]``。

6. 类型与数量：``client_num`` 参与 ``range``/整除时必须取整；数据量按
   每对 ``(x_train, t_train)`` 的样本数 ``len(t_train)`` 计算权重。
"""

from ..common.Non_LLD_simulate import generate_Non_LLD_MNIST_data
from .member import Server, Client
from ..common.sampling import sampling_without_replacement
from ..config.load_toml import load_tool
from ..model.basis.optimizer import Adam


class CommunicateManager:

    def __init__(self, model, optimiser=Adam, client_num=10, cold_start=True):
        """
        初始化联邦系统。

        Parameters
        ----------
        model：模型“工厂”或实例。
            * 推荐传工厂：``lambda: SimpleModel(784, 50, 10)``，每次调用都
              产出一个全新模型，保证各客户端彼此独立；
            * 也兼容传无参可实例化的类，或无参模型实例。
            【修改说明】原来直接写 ``model()``，对需要构造参数的
            ``SimpleModel(784,50,10)`` 会抛 TypeError（缺 3 个位置参数）。
            这里改为统一走 _build_model()，并在需要时给出明确提示。
        optimiser：优化器类，默认 Adam
        client_num：客户端总数
        cold_start：True 表示新建服务器模型；False 表示传入的已是模型实例
        """

        self.clients = [0] * client_num
        self.model = model          # 记下模型工厂/类，供后续创建客户端使用
        self.optimiser = optimiser  # 记下优化器类

        if cold_start:
            self.server = Server(self._build_model(), self.clients)  # 新建服务器模型，获取非共享的新模型
        else:
            self.server = Server(model, self.clients)                # 使用传入实例


    def _build_model(self):
        """
        按统一规则产出一个“全新的”模型实例。

        Returns
        -------
        model：可直接用于训练的模型实例

        规则：
        * 传的是工厂（可调用且不是类，如 lambda）→ 调用它；
        * 传的是类 → 尝试无参实例化；若该类需要参数，给出明确提示；
        * 传的是实例 → 深拷贝一份，避免服务器与客户端共享同一份参数。
        """
        import copy
        if callable(self.model) and not isinstance(self.model, type):
            #判断一个对象是否可以像函数一样使用括号调用,判断传入的东西是不是一个类
            #true意味着它是一个模型工厂
            return self.model()                 # 工厂：每次产出新实例
        if isinstance(self.model, type):
            #尝试实例化，若有缺失参数等原因不能创建抛错误
            try:
                return self.model()             # 无参类可直接实例化
            except TypeError as e:
                raise TypeError(
                    "模型类需要构造参数，请改传工厂，例如 "
                    "communicate_manager(lambda: SimpleModel(784, 50, 10), ...)"
                ) from e
        return copy.deepcopy(self.model)        # 实例：深拷贝，避免共享


    def communicate(self, participate_proportion=0.3, epoch=2, mu=None):
        """
        执行一轮联邦训练。

        Parameters
        ----------
        participate_proportion：float，本轮参与的客户端比例 (0,1]
        epoch：int，每个客户端本地训练的轮数
        mu：float or None，【FedProx】近端项强度；None 表示读取配置文件里的
            punish（默认 0.01）。传 0 则退化为普通 FedAvg，便于做对照实验。

        Returns
        -------
        list：本轮聚合得到的全局参数（扁平数组列表）
        """

        # ------------------------------------------------------------------
        # 第 1 步：确定参与者数量与索引
        # 【修改说明】原代码 client_num = len*0.3 是浮点数，既不能直接 range，
        # 也不能做 10 // client_num 之外的整数运算。这里 int() 取整并至少保留 1 个。
        # ------------------------------------------------------------------
        client_num = max(1, int(len(self.clients) * participate_proportion))
        #转整数方便索引使用，确保至少有一个客户端参加训练

        # sampling_without_replacement 返回的是“每次采样一个列表”的嵌套列表，
        # 本处只要一次采样，所以取 [0] 拿到真正要用的索引列表。
        idx_list = sampling_without_replacement(
            [i for i in range(len(self.clients))], client_num, 1)[0]

        # 每个参与客户端分到的“排除类别数”：把 10 类尽量平均切开。
        # 【修改说明】原写法 10 // client_num 在 client_num 更大时会得到 0，
        # 导致每个客户端都不排除任何类、数据完全一样。这里至少保留 1。
        classes_per_client = max(1, 10 // client_num)

        data_list = generate_Non_LLD_MNIST_data(client_num, classes_per_client)
        # mnist 数据集中各数字的图片数量不同，这里当作抽样数量各不相同，
        # 不做随机数据量处理 —— 正因如此，FedAvg 必须按样本数加权，
        # 否则数据多的客户端会被“稀释”。

        # ------------------------------------------------------------------
        # 第 2 步：FedAvg 聚合函数
        # 【修改说明】原实现 global_W = sum(w * p ...) 直接对“参数列表”整体做
        # 加法，而模型参数本身是“多个数组组成的列表”，列表乘浮点会报错。
        # 正确做法是：对每一个参数数组，按各客户端的样本数权重做加权求和，
        # 再把结果逐项放回结果列表。
        # ------------------------------------------------------------------
        def FedAvg(items):
            """
            联邦平均：按各客户端本地样本数加权，逐参数求平均。

            【修正说明】原实现有两个隐患，一旦启用"舍弃变化过小的上传"就会出错：
              1. 权重来自全体 data_list 的样本数，被舍弃的客户端仍占分母，
                 导致保留者权重和 < 1，全局参数被整体缩小；
              2. 权重是按"全体客户端的顺序"排列的，而实际上传列表已跳过部分客户端，
                 按位置取权重会出现"张冠李戴"（第 k 个上传者拿了另一个客户端的权重）。
            现在把"参数 + 该客户端样本数"打包成一个元组传入，分母只算保留者，
            权重与参数严格一一对应。

            Parameters
            ----------
            items：list of tuple，每个元素是 (客户端参数列表, 该客户端样本数)

            Returns
            -------
            list：聚合后的全局参数，形状与单个客户端参数列表一致
            """
            if not items:
                return None

            # 分母只用"实际上传者"的样本数，保证权重和为 1
            size_list = [size for _, size in items]
            total_size = sum(size_list)
            weight_list = [s / total_size for s in size_list]

            # 逐项（第 i 个参数数组）加权求和，参数与权重下标严格对齐
            num_arrays = len(items[0][0])
            global_params = []
            for i in range(num_arrays):
                acc = items[0][0][i] * weight_list[0]
                for k in range(1, len(items)):
                    acc = acc + items[k][0][i] * weight_list[k]
                global_params.append(acc)
            return global_params

        # ------------------------------------------------------------------
        # 第 3 步：逐个客户端完成“载入全局参数 -> 本地训练 -> 收集参数”
        # ------------------------------------------------------------------
        # 先给服务器参数拍一份快照，作为本轮所有客户端共同的“起点”和目标。
        global_snapshot = self.server.snapshot()
        mu_value = self.server.punish if mu is None else mu

        uploaded = []  # 收集各客户端上传的本地参数
        for idx, (x_train, t_train) in zip(idx_list, data_list):#对每个客户端索引进行操作
            # 懒创建客户端
            if self.clients[idx] == 0:
                self.clients[idx] = Client(self.model, self.optimiser)

            client = self.clients[idx]

            # 关键：每轮都从全局参数出发，而不是沿用上一轮自己的本地参数。
            # 这样近端项 w − w_global 才有明确含义，聚合也不会层层累积漂移。
            client.load_params(global_snapshot)

            # 本地训练：把 global_snapshot 与 μ 一起传下去，由 Trainer 在
            # 每个 batch 更新前叠加 μ·(w − w_global)，这就是 FedProx 的核心。
            cur_params = client.train_communicate(x_train,
                                                  t_train,
                                                  epoch=epoch,
                                                  global_params=global_snapshot,
                                                  mu=mu_value)

            delta=client.params_delta(global_snapshot)#计算本轮参数偏差
            threshold=load_tool("organization").get("upload_delta_threshold",1.8)

            if threshold>0 and delta<threshold:
                continue

            # 【修正】复制参数副本 + 带上本客户端样本数：
            #   * 复制副本：cur_params 是 client.model.params 的活引用，下一轮
            #     load_params 会原地改写它，导致 uploaded 里所有条目最终都指向同一份参数；
            #   * 带样本数：FedAvg 的分母只算保留者，权重与参数一一对应。
            uploaded.append(([p.copy() for p in cur_params], len(t_train)))

        # ------------------------------------------------------------------
        # 第 4 步：聚合 -> 更新服务器全局参数
        # ------------------------------------------------------------------
        if uploaded:
            new_global = FedAvg(uploaded)
            self.server.update(new_global)#若本轮被采纳进行服务器参数更新
            return new_global
        else:
            print("偏差太小，本轮放弃")
            return global_snapshot#放弃时返回原先的快照
