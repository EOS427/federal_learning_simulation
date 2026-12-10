"""
注解由workbuddy撰写

SimpleModel：参数与梯度的“引用共享”关系说明
============================================

一、这个模型长什么样
--------------------
一个最简单的全连接分类网络，数据流向是::

    输入 x -> Affine(layer0) -> Affine(layer1) -> SoftmaxWithLoss(layer2) -> 损失

forward() 顺着这条链算一遍得到损失；backward() 逆着走一遍算梯度。
以 MNIST 为例，构造参数是 input_size=784、hidden_size=50、
output_size=10，即 784 -> 50 -> 10 的两层网络。

二、参数和梯度住在哪里
----------------------
每个层对象**自己保管**自己的参数和梯度，两个普通列表：

* Affine 层：``self.params = [W, b]``（权重和偏置），
  ``self.grads = [zeros_like(W), zeros_like(b)]``（对应的梯度容器，初值全零）。
* SoftmaxWithLoss 层没有可学习参数，但为了接口统一，
  ``self.params`` 和 ``self.grads`` 都是空列表 []。

本模型在 __init__ 里用 ``append`` 把各层的这两个列表收集到
``self.params`` / ``self.grads``（见下方第六节的注意事项）。

三、什么是“引用共享”（本文核心）
--------------------------------
Python 里 ``W = 某个数组`` 并不是把数组复制一份，而是让变量名 W
**指向**那个数组对象。affine 层把 W 放进 ``self.params``，模型再把层的
列表收进 ``self.params``——自始至终只有**一个数组对象**，只是有好几个
名字从不同的地方指着它。

这带来一个关键效果：只要有人**原地修改数组的内容**，所有持有这个
引用的地方立刻都能看到新值。层在 backward 里改了梯度数组，模型这边
不需要任何“通知”就拿到了新梯度——靠的就是这层引用关系。

四、forward / backward / update 各自改了什么
--------------------------------------------
* forward（前向）：**只读不改**。它读取 ``self.params`` 里的 W、b 做矩阵
  乘法，并把输入缓存到 ``self.x`` 供反向使用；既不改参数，也不碰梯度。
* backward（反向）：**不改参数，但原地写梯度**。梯度通过 ``return``
  往上游传递，同时用 ``self.grads[0][...] = dW`` 把本层梯度**原地写进**
  那个共享数组。注意层并不是把梯度“交给”模型，而是直接写进那块
  模型也能看到内存。
* optimizer.update（优化器）：**才真正原地改参数**。形如
  ``params[i] -= lr * grads[i]``，``-=`` 对数组是原地运算，改的还是
  那个共享的参数数组，于是层和模型看到的参数同时更新。

  一句话：forward 只读，backward 写梯度，update 写参数。

五、最重要的陷阱：改内容 ≠ 改引用
----------------------------------
同样一行“赋值”，写法不同，结果天差地别::

    self.grads[0][...] = dW    # 正确：把 dW 的元素填进原数组，引用不变
    self.grads[0] = dW         # 错误：让 self.grads[0] 改指向新数组

第二种写法会**断开共享**：层的 grads[0] 指向了新数组，而模型的列表里
仍指向旧的全零数组，优化器拿到的永远是零梯度，参数不再更新，而且
不会报任何错。本项目各层统一用 ``[...]`` 写法，正是为了守住引用。

六、结合本项目代码的几点提醒
----------------------------
1. 本模型用 ``self.params.append(layer.params)`` 收集参数，得到的是
   “列表的列表”（嵌套结构），例如
   ``[[W0, b0], [W1, b1], []]``。而 ``basis/optimizer.py`` 的 update
   期望的是**扁平**的一维列表 ``[W0, b0, W1, b1]``，里面直接写
   ``params[i] -= ...``。若把当前嵌套结构直接交给优化器，会对列表做
   减法而报错。若要接上 Trainer 训练，应改成
   ``self.params += layer.params``（extend 展开）这种扁平收集方式。
2. ``basis/layers.py`` 的 Affine.backward 里仍按旧写法引用 ``self.W``，
   但 W 现在已移入 ``self.params[0]``，这处遗留引用需要留意。
3. SoftmaxWithLoss 的 params/grads 是空列表，被 append 后会在收集结果
   里留下一个空 []，这也是嵌套结构不与优化器兼容的原因之一。

七、Trainer 到 Layer 的间接修改关系（对前文的重要补充）
--------------------------------------------------------
前面第四节说“层写梯度、优化器写参数”，站在层的角度描述；现在把视角
拉到最外层，回答一个问题：Trainer 能不能改到层里的数组？答案是能，
而且是**间接**改到的，整条链如下::

    Trainer.fit()
      ├─ model.forward() / model.backward()
      │     调用链走到各层，层把自己的梯度原地写进 self.grads
      ├─ params, grads = remove_duplicate(model.params, model.grads)
      │     浅拷贝列表外壳，grads[i] += grads[j] 原地累加梯度数组
      ├─ clip_grads(grads, max_grad)
      │     grad *= rate 原地缩放梯度数组（若启用）
      └─ optimizer.update(params, grads)
            params[i] -= lr * grads[i] 原地修改参数数组
                  │
                  └─> 这个 params[i] 正是某层 self.params 里的那个 W/b
                      于是层的参数被“隔着模型”改掉了

关键理解：

* Trainer 的代码里**没有一行提到 layer**，它只认 model.params /
  model.grads 这两个列表。之所以能改到层，完全是因为这两个列表的
  元素就是层的数组引用（见第三节的引用共享）。这是“Trainer -> Model
  -> Layer”的间接修改，方向正好与第四节“Layer -> Model”的梯度上报
  相反，两者合起来构成一个闭环。
* remove_duplicate 开头的 ``params[:], grads[:]`` 是**浅拷贝**：只复制
  列表外壳，元素仍是同一批数组。所以 Trainer 累加梯度、裁剪、更新时
  改的都是层的原数组；若这里改成深拷贝，Trainer 就只改到副本，层的
  参数永远不会变，训练会悄无声息地失效。
* 这条链成立有一个**前提**：模型必须把层的数组**扁平**地暴露出来
  （即 ``self.params += layer.params`` 展开成一维），这样
  optimizer 拿到的 params[i] 才直接是层的 W/b。而本模型当前用的是
  ``append``（见第六节第 1 点），收集到的是嵌套列表，params[i] 是子列表
  而非数组，链条会在 optimizer.update 那一步断开（对列表做减法报错）。
  因此把 append 改成 += ，不只是接口对齐，更是打通这条间接修改链的
  必要条件。

一句话总结：Trainer 借助 model 的引用列表，隔空驱动了每一层的梯度
累加、裁剪和参数更新；层浑然不觉，但它的 W/b 每一次迭代都在被 Trainer
间接地改写。

"""

from .basis.layers import Affine,SoftmaxWithLoss
from ..config.choose_proc import PROC
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """
    基础模型接口
    """
    @abstractmethod


    def __init__(self,layer_list):
        """
        初始化

        Parameters
        ----------
        layer_list:list，模型包含的层级列表
        """

        self.params=[]#参数与梯度均为list
        self.grads=[]
        self.layers=layer_list

        # 【修改说明】原来是 self.params.append(layer.params)，得到的是“列表的列表”
        # 例如 [[W0,b0],[W1,b1],[]]。但优化器（optimizer.py）和训练器（trainer.py）
        # 都期望一维扁平列表 [W0,b0,W1,b1]，里面直接做 params[i] -= ...。
        # 如果把嵌套结构交给它们，会对“列表”做减法而报错，训练无法启动。
        #
        # 这里改用 extend（等价于 self.params += layer.params）：把每层的参数数组
        # 一次性摊平进同一个列表。这样做有两个好处：
        #   1. 形状对齐：params/grads 变成 [W0,b0,W1,b1]，与优化器下标一一对应；
        #   2. 引用不变：extend 放进去的仍是各层持有的那个数组对象，所以优化器
        #      原地修改 params[i] 时，改的依旧是层的真实权重，引用共享不被破坏。
        # SoftmaxWithLoss 的 params 是空列表，extend 它相当于什么都没加，正好跳过。

        for layer in layer_list:#照列表内容初始化参数和梯度
            self.params.extend(layer.params)
            self.grads.extend(layer.grads)


    def forward(self, input, tag, is_one_hot=False):
        """
        向前传播

        Parameters
        ----------
        input：二维PROC列表，输入数据
        tag：”二维PROC列表，正确解标签
        is_one_hot：bool，是否使用one_hot形式标签

        Returns
        -------
        视情况返回得分或损失
        """
        ...


    def backward(self):
        """
        向后传播

        Returns
        -------
        返回向后传播的梯度
        """
        ...




class SimpleModel(BaseModel):
    """
    简单模型

    两层affine加一层softmaxwithloss，用于测试
    """

    def __init__(self,input_size,hidden_size,output_size):
        """
        初始化
        Parameters
        ----------
        input_size：int，输入数据长度
        hidden_size：int，中间数据长度
        output_size：int，输出数据长度
        """

        I=input_size
        H=hidden_size
        O=output_size

        layer0=Affine(I,H)
        layer1=Affine(H,O)
        layer2=SoftmaxWithLoss()

        layers=[layer0,layer1,layer2]

        super().__init__(layers)# 父类统一管理 params/grads

    def forward(self,input,tag,is_one_hot=False):
        """
        向前传播

        Parameters
        ----------
        input:二维PROC数组，输入数据
        tag:二维PROC数组,正确解标签，默认为索引形式
        is_one_hot:bool，正确解标签是否为one_hot形式标志量

        Returns
        -------
        loss:二维PROC数组，计算所得损失
        """
        layer0,layer1,layer2=self.layers#取父类layers解包

        inter_val0=layer0.forward(input)
        inter_val1=layer1.forward(inter_val0)
        loss=layer2.forward(inter_val1,tag,is_one_hot)

        return loss


    def score(self, input):
        """
        【新增】干净的推理入口：只跑到输出层拿得分，不经过 SoftmaxWithLoss。

        与 forward(input, tag) 的区别：forward 必须传标签并返回损失，且会把标签
        缓存进 SoftmaxWithLoss；评测只需要"每个样本属于各类的分"，用本方法更合适，
        也不会和训练阶段的损失计算互相污染层内缓存。

        Parameters
        ----------
        input:二维PROC数组，输入数据（NumPy 数组亦可，内部自动转后端）

        Returns
        -------
        score:二维PROC数组，输出层得分 logits，形状 (N, output_size)
        """
        layer0, layer1, _ = self.layers
        x = PROC.asarray(input)
        h = layer0.forward(x)
        return layer1.forward(h)

    def backward(self):
        """
        反向传播

        Returns
        -------
        dx:输入数据的梯度
        """
        layer0, layer1, layer2 = self.layers

        dinter_grad0=layer2.backward()
        dinter_grad1=layer1.backward(dinter_grad0)
        dx=layer0.backward(dinter_grad1)

        return dx




class Evaluation_model(BaseModel):
    """
    去除softmaxwithloss的simplemodel，用于评测
    """

    def __init__(self,input_size,hidden_size,output_size):
        """
        初始化
        Parameters
        ----------
        input_size：int，输入数据长度
        hidden_size：int，中间数据长度
        output_size：int，输出数据长度
        """

        I=input_size
        H=hidden_size
        O=output_size

        layer0=Affine(I,H)
        layer1=Affine(H,O)

        layers=[layer0,layer1]

        super().__init__(layers)# 父类统一管理 params/grads

    def forward(self, input, tag=None, is_one_hot=False):
        """
        向前传播（评测专用：只输出各类得分，不计算损失）。

        【修正说明】
          1. 原实现写 layer0,layer1,layer2=self.layers，但 Evaluation_model
             只有 2 层，调用即抛 ValueError: expected 3, got 2；改为解包 2 层。
          2. 原签名强制要求 tag，但评测根本不需要标签；现在 tag 默认 None 并可忽略，
             保留参数只为兼容旧调用形态。
          3. 入口统一用 PROC.asarray 把可能来自 NumPy 的测试集转到当前后端，
             避免 GPU 环境下 "Implicit conversion to a NumPy array is not allowed"。

        Parameters
        ----------
        input:二维PROC数组，输入数据
        tag:忽略，保留仅为兼容
        is_one_hot:忽略，保留仅为兼容

        Returns
        -------
        score:二维PROC数组，模型得分（logits）
        """
        input = PROC.asarray(input)
        layer0, layer1 = self.layers#取父类layers解包（评测模型只有 2 层）

        inter_val0 = layer0.forward(input)
        score = layer1.forward(inter_val0)

        return score


    def backward(self,dout):
        """
        反向传播

        Parameters
        ----------
        dout:二维PROC数组，上方传入的梯度

        Returns
        -------
        dx:输入数据的梯度
        """
        layer0, layer1 = self.layers

        dinter_grad1=layer1.backward(dout)
        dx=layer0.backward(dinter_grad1)

        return dx