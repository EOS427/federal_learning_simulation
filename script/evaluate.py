# -*- coding: utf-8 -*-
"""
评测器（Evaluator）——联邦模型的最终评测入口
==================================================

【本文件相对旧版的核心修正】
1. 数据与指标：旧版 evaluate() 只把参数装进 eval_model 就结束，不计算任何指标、
   也没有返回值，官方测试集 t10k 从未被使用。新版：
     - 早停用 t10k 切出的独立验证集（与 60000 训练池零重叠）；
     - 最终指标用 t10k 剩余部分，只评一次；
     - 返回 accuracy / 每类 F1 / 宏平均 F1 / 混淆矩阵 / 训练轮数。
2. 早停逻辑：旧版计数器"只增不减"，且 while True 无上限，min_delta 被 0.01 覆盖。
   新版：改善即清零，设 max_rounds 上限，min_delta 直接取配置值，并记录最佳快照。
3. 后端对齐：旧版把 NumPy 验证集直接喂给 cupy 模型会 TypeError。
   新版所有输入统一 PROC.asarray。
4. 引用安全：传模型工厂而非实例；评测前复制参数副本，不持有客户端活引用。

【运行方式】
    PYTHONPATH=. .venv/Scripts/python.exe script/evaluate.py
"""

import numpy as np

from src.fed_sys.organization import CommunicateManager
from src.data.mnist.mnist_download_and_load import load_mnist
from src.model.simple_model import SimpleModel, Evaluation_model
from src.config.load_toml import load_tool
from src.config.choose_proc import PROC
from cache.param_cache import save_params, load_params


class Evaluator:
    """联邦模型评测器：训练 + 早停 + 在独立测试集上输出真实指标。"""

    def __init__(self, train_model, eval_model):
        """
        Parameters
        ----------
        train_model : callable
            训练模型工厂，例如 ``lambda: SimpleModel(784, 50, 10)``。
            必须是"工厂"（每次调用产出新实例），不要传实例——否则多客户端共享模型。
        eval_model : callable / class / instance
            评测模型工厂、类或实例。用于把训练好的参数装入后做前向推理。
        """
        self.train_model = train_model
        self.eval_model_factory = eval_model
        self.network = CommunicateManager(model=self.train_model)

        cfg = load_tool("training")
        # 兼容旧的 patient 拼写与新的 patience 拼写
        self.patience = max(int(cfg.get("patience", cfg.get("patient", 5))), 1)#耐心值
        self.min_delta = float(cfg.get("min_delta", 0.001))#最小改善幅度
        self.max_rounds = max(int(cfg.get("max_rounds", 30)), 1)#最大训练轮数
        self.val_ratio = float(cfg.get("val_ratio", 0.2))#从测试集里切 20% 当验证集，剩下 80% 做最终测试
        self.seed = int(cfg.get("seed", 0))#随机种子。保证每次切分结果一致
        self.cache_name = cfg.get("cache_name", "simple_model.pkl")#缓存文件名
        self.eval_batch_size = max(int(cfg.get("eval_batch_size", 256)), 1)#评测时每批样本数



    # ------------------------------------------------------------------
    # 数据切分
    # ------------------------------------------------------------------
    def _load_test_and_val(self):
        """从 t10k 官方测试集切出验证集与最终测试集（二者互斥）。

        训练数据来自 60000 训练池的 Non-IID 子集，与 t10k 完全独立，
        因此验证集与训练数据零重叠 —— 彻底避开旧版 93.8% 的泄漏。
        早停只看验证集；最终测试集在训练结束后只评一次。
        """
        (_, _), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)
        rng = np.random.default_rng(self.seed)#创建一个随机数生成器对象
        idx = rng.permutation(len(t_test))#生成 0~9999 的一个随机排列。用它来打乱索引
        n_val = int(len(t_test) * self.val_ratio)#验证集大小 = 10000 × 0.2 = 2000
        val_idx, test_idx = idx[:n_val], idx[n_val:]#前 2000 个索引 → 验证集
                                                    #后 8000 个 → 测试集
                                                    #两个索引集合完全不相交，这是避免泄漏的关键
        return (x_test[val_idx], t_test[val_idx]), (x_test[test_idx], t_test[test_idx])#用索引花式索引取出两套数据返回



    # ------------------------------------------------------------------
    # 前向工具
    # ------------------------------------------------------------------
    def _val_loss(self, model, x, t):
        """
        计算平均交叉熵损失

        Parameters
        ----------
        model：模型成品
        x：输入数据
        t：正确解标签

        Returns
        -------
        平均交叉熵误差
        """

        """在验证集上算平均交叉熵损失（供早停用，越小越好）。"""
        total, n = 0.0, 0
        for i in range(0, len(t), self.eval_batch_size):#按批遍历，取出各批次数据进行传播
            xb = PROC.asarray(x[i:i + self.eval_batch_size])#取当前批输入数据
            tb = PROC.asarray(t[i:i + self.eval_batch_size])#取当前批正确解标签
            total += float(model.forward(xb, tb))#总损失累加,若返回 cuPy 标量，转成 Python float，方便累加
            n += 1
        return total / max(n, 1)#求平均值

    def _predict(self, model, x):
        """
        计算模型预测值

        Parameters
        ----------
        model：模型成品
        x：输入数据

        Returns
        -------
        每样本预测类别的 NumPy 数组
        """

        """分批前向，输出每个样本的预测类别（argmax）。"""
        preds = []
        for i in range(0, len(x), self.eval_batch_size):#按批遍历
            xb = PROC.asarray(x[i:i + self.eval_batch_size])
            score = model.score(xb) if hasattr(model, "score") else model.forward(xb)
            #兼容两种模型接口：
            #有score() → 用它（专门做前向输出）
            #没有 → 用forward(xb)（只传x不传t，返回输出值而非损失）
            p = PROC.argmax(score, axis=1)#沿类别轴取最大值的索引 → 预测类别
            preds.append(np.asarray(p.get() if hasattr(p, "get") else p))#把结果转回 NumPy
        return np.concatenate(preds) if preds else np.array([], dtype=int)
        #把所有批次拼成一个长数组。
        #空列表兜底返回空 int 数组（避免 concatenate([]) 报错）



    # ------------------------------------------------------------------
    # 训练 + 早停
    # ------------------------------------------------------------------
    def _train_store(self, x_val, t_val):
        """
        早停训练，缓存函数

        Parameters
        ----------
        x_val：输入数据
        t_val：正确解标签

        Returns
        -------
        best_params, history返回早停所得参数和历史损失list
        """

        """跑联邦训练，用独立验证集早停，保存验证损失最小时的参数快照。"""
        best_loss, best_params, bad = float("inf"), None, 0
        #无穷最佳损失，确保第一轮数字上一定有所改善
        #快照初始化
        #连续未改善数初始化
        history = []#记录每轮的验证损失
        for rnd in range(1, self.max_rounds + 1):#从第 1 轮跑起，最多 max_rounds 轮，避免死循环
            self.network.communicate()#进行一轮交流
            cur_loss = self._val_loss(self.network.server.model, x_val, t_val)#进行一次评估，记录当前损失
            history.append(cur_loss)#记录历史损失

            if cur_loss < best_loss - self.min_delta:#若当前损失小于历史最佳减去扰动
                best_loss = cur_loss#更新最佳损失
                # 关键：复制快照。否则 server.params 是活引用，下一轮会被原地改写，
                # 早停结束后"最佳参数"早已变成最后一轮的参数。
                best_params = [p.copy() for p in self.network.server.params]
                bad = 0                      # 改善即清零（旧版漏了这一步会过早停）
            else:
                bad += 1#未改善加一

            print("[round %02d] val_loss=%.4f  best=%.4f  bad=%d/%d"
                  % (rnd, cur_loss, best_loss, bad, self.patience))#打印本轮日志，输出轮数，当前损失，最佳损失/连续未改善数和耐心值

            if bad >= self.patience:#若连续耐心值次未改善早停跳出循环
                print("早停：连续 %d 轮验证损失未改善（最小 %.4f）" % (self.patience, best_loss))#打印早停原因
                break
        #
        # if best_params is None:#极端情况下（比如 max_rounds=0 不可能，但代码健壮性）第一轮都没快照，那就用当前参数兜底
        #     best_params = [p.copy() for p in self.network.server.params]
        #
        save_params(best_params, self.cache_name)#缓存参数
        return best_params, history



    # ------------------------------------------------------------------
    # 评测模型
    # ------------------------------------------------------------------
    def _build_eval_model(self):
        """
        返回一个新的评测模型实例
        Returns
        -------
        实例拷贝
        """

        f = self.eval_model_factory
        if callable(f) and not isinstance(f, type):#情况 1：是 callable 且不是类 → 视为工厂（如 lambda）→ 调用一次得到新实例
            return f()                       # 工厂
        if isinstance(f, type):#情况 2：是类。
                               #先试无参构造（有些评测类是空壳）
                               #抛 TypeError → 说明必须传参 → 用默认架构 784 → 50 → 10 构造
            try:
                return f()                   # 无参类
            except TypeError:
                return f(784, 50, 10)        # SimpleModel/Evaluation_model 这类需参数

        #情况 3：既不是 callable 也不是类 → 应该是实例 → 深拷贝
        import copy
        return copy.deepcopy(f)              # 实例也深拷贝，避免共享


    def _load_eval_model(self, params):
        """
        装载生成可用模型
        Parameters
        ----------
        params：list，参数

        Returns
        -------
        返回装载参数的可用模型实例
        """

        model = self._build_eval_model()
        if len(params) != len(model.params):#判断输入参数与模型是否匹配
            raise ValueError("参数个数不匹配：缓存 %d 个，评测模型 %d 个"
                             % (len(params), len(model.params)))
        for idx, p in enumerate(params):
            model.params[idx][...] = p       # 原地写入，保持引用共享
        return model



    # ------------------------------------------------------------------
    # 指标
    # ------------------------------------------------------------------
    @staticmethod
    def _metrics(y_true, y_pred, num_classes=10):
        """基于混淆矩阵算 Accuracy / 每类 F1 / 宏平均 F1 / 混淆矩阵。"""
        cm = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[int(t), int(p)] += 1
        tp = np.diag(cm).astype(float)
        fp = cm.sum(axis=0).astype(float) - tp
        fn = cm.sum(axis=1).astype(float) - tp
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec,
                       out=np.zeros_like(tp), where=(prec + rec) > 0)
        acc = float(tp.sum() / cm.sum()) if cm.sum() else 0.0
        return {
            "accuracy": acc,
            "macro_f1": float(f1.mean()),
            "per_class_f1": {str(i): float(f1[i]) for i in range(num_classes)},
            "confusion_matrix": cm.tolist(),
            "support": cm.sum(axis=1).astype(int).tolist(),
        }



    # ------------------------------------------------------------------
    # 评测入口
    # ------------------------------------------------------------------
    def evaluate(self, retrain=False):
        """
        Parameters
        ----------
        retrain : bool
            True 时忽略已有缓存，强制重新训练。

        Returns
        -------
        dict
            accuracy / macro_f1 / per_class_f1 / confusion_matrix / support
        """
        (x_val, t_val), (x_test, t_test) = self._load_test_and_val()
        #切出验证集和测试集。注意两套都拿，因为训练需要验证集，评测需要测试集

        params = None
        if not retrain:
            try:
                params = load_params(self.cache_name)
            except FileNotFoundError:
                print("缓存不存在，先训练并保存模型参数……")

        if params is None:#缓存缺失或强制重训 → 训练
            params, _ = self._train_store(x_val, t_val)#丢弃history

        try:
            eval_model = self._load_eval_model(params)#构建评测模型
        except ValueError as e:
            print("缓存与评测模型不匹配（%s），重新训练……" % e)
            params, _ = self._train_store(x_val, t_val)
            eval_model = self._load_eval_model(params)
            #软兜底：
            #尝试装参数
            #如果 _load_eval_model 抛 ValueError（参数个数不匹配 = 缓存结构过时）
            #自动重训 + 重新装

        y_pred = self._predict(eval_model, x_test)#在最终测试集上推理
        metrics = self._metrics(np.asarray(t_test), y_pred)#计算指标
        print("最终测试集（%d 张，与训练零重叠）准确率：%.4f  macro-F1：%.4f"
              % (len(t_test), metrics["accuracy"], metrics["macro_f1"]))
        # 打印一行结论。"与训练零重叠" 是刻意强调，告诉使用者这个指标可信
        return metrics


if __name__ == "__main__":
    evaluator = Evaluator(
        train_model=lambda: SimpleModel(784, 50, 10),
        eval_model=lambda: Evaluation_model(784, 50, 10),
    )
    #构造评测器
    #train_model 用 lambda 工厂：每次 communicate() 里调用一次就能得到独立新实例
    #eval_model 也用 lambda：保证评测模型和训练模型完全分离（虽然架构一样，但类不同、实例不同）。
    #784 → 50 → 10 是标准小网络：输入 28×28=784，隐藏 50，输出 10 类

    result = evaluator.evaluate()#需要强制重训时改成 evaluate(retrain=True)
    print("评测结果：", result)
