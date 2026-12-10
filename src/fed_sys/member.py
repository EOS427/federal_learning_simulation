import copy

from ..config.choose_proc import PROC
from..model.train.trainer import Trainer
from ..model.basis.optimizer import Adam
from ..common.Non_LLD_simulate import generate_Non_LLD_MNIST_data
from ..config.load_toml import load_tool


class Client:
    """
    客户端
    """

    def __init__(self,model,optimizer=Adam):
        """
        初始化

        Parameters
        ----------
        model：class 或 实例，模型；若传的是类，会自动实例化
        optimizer：class 或 实例，优化器；若传的是类，会自动实例化
        """

        # 【修改说明】communicate_manager 里传进来的是“模型工厂/类/优化器类”，
        # 而不是实例。若直接把类交给 Trainer，Trainer 调用 model.forward(...)
        # 时拿到的是未绑定方法、optimizer.update 也会把 params 当成 self，全部会出错。
        # 这里统一判断：
        #   * 可调用且不是类（如 lambda 工厂）-> 调用它，产出全新实例；
        #   * 是 type（类）-> 实例化；
        #   * 已经是实例 -> 【修正】深拷贝一份，避免多个客户端共享同一个模型对象。
        #     （原写法原样使用实例，导致传实例时所有客户端共用一套参数，
        #      FedAvg 聚合时拿到的是同一份数组引用，等价只算最后一个客户端。）
        # 保证每个客户端都拿到彼此独立的模型/优化器实例。
        if callable(model) and not isinstance(model, type):
            model = model()
        elif isinstance(model, type):
            model = model()
        else:
            model = copy.deepcopy(model)
        if isinstance(optimizer, type):
            optimizer = optimizer()
        elif optimizer is not None:
            # 传进来的若是优化器实例，同样要深拷贝，避免共享 m/v 动量状态
            optimizer = copy.deepcopy(optimizer)

        self.model=model
        self.trainer=Trainer(model,optimizer)#配置训练器


    def clipping(self,params):
        """
        简单裁剪
        Parameters
        ----------
        params：list，模型的参数（扁平数组列表）

        Returns
        -------
        clipped_params:list,经裁剪参数
        """

        # 【修改说明】原实现只取 params[0]，返回的列表长度也只剩 1，等于把模型
        # 其它层的参数全丢了；而且一旦列表里混入非数组（如空层），会直接崩溃。
        # 这里改为“逐个数组按自身范数归一化”，保持列表长度与形状不变，
        # 这样裁剪后的参数仍能整体回传给服务器做 FedAvg。
        clipped_params=[]
        for vec in params:
            vec_len=PROC.linalg.norm(vec)#求模长
            # 范数为 0 时避免除零，保持原样
            clipped_params.append(vec/vec_len if float(vec_len)>0 else vec)
        return clipped_params


    def noising(self,params,noise_multiplier=0.3):
        """
        简单噪声处理

        Parameters
        ----------
        params：list，模型的参数（扁平数组列表）
        noise_multiplier：float，噪声乘子

        Returns
        -------
        noised_params:list,经加噪参数

        """

        # 【修改说明】同 clipping：原实现只处理 params[0]，会把其余层参数丢掉。
        # 这里改为对每个参数数组分别叠加同形状的高斯噪声，长度与形状保持不变。
        noised_params=[]
        for vec in params:
            noise=noise_multiplier*PROC.random.randn(*vec.shape)#生成高斯分布并处理
            noised_params.append(vec+noise)#加上噪音
        return noised_params


    def load_params(self,params):
        """
        【FedProx 新增】把服务器下发的全局参数载入本地模型。

        Parameters
        ----------
        params：list，服务器本轮的全局参数快照（扁平数组列表）

        为什么需要它？FedProx 每一轮都要求客户端“从全局模型出发”做本地训练，
        而不是接着上一轮自己那份参数继续训。否则本地参数会年年累积偏离，
        近端项也就失去了意义。这里用 [...] 原地写入，保持层内部持有的数组
        对象不变（引用共享），把新值填进去即可。
        """
        for i in range(len(params)):
            self.model.params[i][...] = params[i]

    def train_communicate(self,x_train,t_train,epoch=2,global_params=None,mu=0.0):
        """
        训练与交流

        Parameters
        ----------
        x_train：二维PROC数组，训练输入集
        t_train：二维PROC数组，训练正确解标签
        epoch：int，完整遍历训练集次数
        global_params：list or None，【FedProx 新增】服务器下发的全局参数，
            作为本地训练时近端项“拉住”的目标；None 表示不启用（等价 FedAvg）
        mu：float，【FedProx 新增】近端项强度系数，越大越向全局参数靠拢

        Returns
        -------
        返回客户的模型参数
        """


        # 【修改说明】原来只传了 max_epoch，FedProx 的近端项根本没有机会生效。
        # 这里把 global_params 与 mu 一路透传给 Trainer.fit，由它在每个 batch
        # 更新前把 μ·(w − w_global) 叠加到梯度上。mu=0 或 global_params=None 时，
        # Trainer 内部会自动跳过，行为与普通 FedAvg 完全一致。
        self.trainer.fit(x_train,t_train,max_epoch=epoch,
                         global_params=global_params,mu=mu)
        return self.model.params


    def params_delta(self,global_params):
        """
        计算本地参数和全局参数偏差

        Parameters
        ----------
        global_params：list，全局参数

        Returns
        -------
        返回float偏差参数
        """

        # 【修正】原式：float(PROC.sum((local-glob))**2) 是"先求和再平方"，
        # 正负误差会互相抵消，得到的根本不是 L2 范数（实测 0.25，正确应为 1.75）。
        # 正确口径与文档一致：先逐元素平方再求和，最后对每个参数数组累加后开方。
        delta_sum=0.0
        for local,glob in zip(self.model.params,global_params):
            delta_sum += float(PROC.sum((local - glob) ** 2))

        return delta_sum ** 0.5









class Server:
    """
    服务器
    """

    def __init__(self,model,client_list):

        self.model=model
        self.params=model.params

        self.clients=client_list

        # 【修改说明】原写法 .get("organization") 取不到值，会返回你手工塞进去的
        # ValueError 对象，后面拿它当数字用必然崩溃。pyproject.toml 里真正的键是
        # [organization] 下的 punish，应为 .get("punish")，读到 0.01 这个 float。
        self.punish=load_tool("organization").get("punish",0.01)#读取近端项强度 μ

    def snapshot(self):
        """
        【FedProx 新增】把全局参数复制一份快照下发。

        Returns
        -------
        list：与 self.params 逐项同形状、但数据独立的参数副本。

        为什么必须复制？因为 FedProx 要计算 w − w_global，如果客户端直接拿
        服务器参数的“引用”去训练，训练过程会原地改掉服务器那份数组，
        导致 w_global 跟着变，近端项就等于 0，整个算法失效。
        这里逐个 copy，保证服务器参数在下发期间保持不变。
        """
        return [p.copy() for p in self.params]

    def update(self,global_params):
        """
        【FedProx 新增】用聚合后的全局参数替换服务器参数。

        Parameters
        ----------
        global_params：list，FedAvg 聚合出的新全局参数（扁平数组列表）

        【修改说明】不能只写 self.model.params = global_params。
        因为 SimpleModel.forward 实际走的是各层 layer.forward，用的是层内部
        持有的数组；只替换“列表外壳”不会改变那些数组对象，前向依旧用老参数，
        表现为“聚合了但精度纹丝不动”。正确做法是把新值**原地写入**每个数组，
        保持引用不变，层才能看到更新后的权重。
        """
        self.params=global_params
        for i in range(len(global_params)):
            self.model.params[i][...] = global_params[i]


    # def communicate(self):




def main():
    client=Client()
    print(client.clipping(PROC.array([1,2,3])))

if __name__=="__main__":
    main()