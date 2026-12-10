# -*- coding: utf-8 -*-
"""
模型参数的 pickle 缓存工具
=====================================================================

本模块只做两件事，对应两个函数：

    1. save_params(params, name) : 传入数组 -> 存成 .pkl 文件
    2. load_params(name)         : 有缓存则读出；没有则抛出错误（FileNotFoundError）

设计上刻意保持"简单 + 健壮"：

    * 保存函数：你给它数组（单个数组 / 数组列表 / 字典都行），它负责落盘；
    * 读取函数：你给它文件名，它负责读回；文件不存在时明确报错，
      而不是偷偷返回一个空值——这样调用方必须处理"缓存缺失"的情况。

【最重要的一个坑：cupy 数组不能直接 pickle 持久化】
---------------------------------------------------------------------
联邦学习项目默认用 GPU(cupy) 作为计算后端，模型参数是 cupy 数组。
但 cupy 数组 pickle 后，换到没装 cupy / 没有显卡的机器就打不开，不可移植。
因此本模块遵循"落盘 numpy、用时 PROC"的原则：

    保存：cupy 数组 --.get()--> numpy 数组 --> pickle 写盘
    读取：pickle 读盘 --> numpy 数组 --PROC.asarray()--> 当前后端数组

这样缓存文件是纯 numpy 数据，任何环境都能读；读出来再按当前配置
（GPU 则 cupy、CPU 则 numpy）转回，数值完全一致。

【路径约定】
---------------------------------------------------------------------
pkl 文件统一放在本模块同级的 pkl/ 子目录下：
    cache/
      ├── param_cache.py     <- 本模块
      └── pkl/               <- 缓存文件目录
            └── xxx.pkl

【导入方式】
---------------------------------------------------------------------
本模块用绝对导入 from src.config...，请从项目根目录运行并保证根目录
在 sys.path 中（项目其它脚本也是这个约定），例如：
    PYTHONPATH=. .venv/Scripts/python.exe -c "from cache.param_cache import ..."
"""

import pickle
from pathlib import Path

from src.config.choose_proc import PROC


# 缓存目录：本文件所在目录(cache/)下的 pkl/ 子目录
# 用 __file__ 定位而不是相对路径，保证从任意工作目录运行都能找对地方
CACHE_DIR = Path(__file__).resolve().parent / "pkl"


def _to_numpy(obj):
    """递归地把对象里的 cupy 数组转换成 numpy 数组，其它类型原样返回。

    支持三种常见结构，覆盖项目中可能出现的参数形式：
        * 单个数组（如一个权重矩阵 W）
        * 数组列表（如 SimpleModel 的扁平参数 [W0, b0, W1, b1]）
        * 字典（如 {'W': W, 'b': b}，只转换值，键保持不动）

    cupy 数组有一个 .get() 方法可以把数据从显存搬回主机内存变成 numpy；
    numpy 数组没有这个方法，所以用 hasattr 判断，两种环境都兼容。
    """
    # cupy 数组：用 .get() 转成 numpy（numpy 数组没有 .get，不会误判）
    if hasattr(obj, "get") and type(obj).__module__.startswith("cupy"):
        return obj.get()
    # 列表 / 元组：逐个元素递归转换，保持原有容器类型
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_numpy(item) for item in obj)
    # 字典：只转换值，键通常是字符串，原样保留
    if isinstance(obj, dict):
        return {key: _to_numpy(value) for key, value in obj.items()}
    # 其它（numpy 数组、数字、字符串等）原样返回
    return obj


def _to_proc(obj):
    """递归地把对象里的 numpy 数组转换成当前后端 PROC 数组，其它类型原样返回。

    这是 _to_numpy 的逆操作：读出来的缓存是 numpy 数据，
    用 PROC.asarray() 转回当前后端（GPU 时是 cupy，CPU 时是 numpy）。
    PROC 是 numpy 时 asarray 等于没转换，因此 CPU/GPU 两种配置下逻辑一致。
    """
    import numpy as np  # 局部导入：只在这里需要判断 numpy 数组类型

    if isinstance(obj, np.ndarray):
        return PROC.asarray(obj)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_proc(item) for item in obj)
    if isinstance(obj, dict):
        return {key: _to_proc(value) for key, value in obj.items()}
    return obj


def _resolve_path(name):
    """把文件名解析成完整路径，自动补上 .pkl 后缀。

    name 既可以是 'model_round1' 也可以是 'model_round1.pkl'，
    调用方不用关心后缀细节。
    """
    if not str(name).endswith(".pkl"):
        name = str(name) + ".pkl"
    return CACHE_DIR / name


def save_params(params, name):
    """把参数数组缓存成 pkl 文件。

    Parameters
    ----------
    params : 数组 / 数组列表 / 字典
        要保存的模型参数。可以是单个 cupy/numpy 数组，
        也可以是数组列表（如扁平参数列表）或值为数组的字典。
        保存前会自动把 cupy 数组转成 numpy，保证缓存可移植。
    name : str
        缓存文件名，可带或不带 .pkl 后缀。
        例如 'global_round10' -> cache/pkl/global_round10.pkl

    Returns
    -------
    pathlib.Path
        实际写入的文件路径，方便调用方记录日志。

    Notes
    -----
    同名文件会被覆盖（相当于"更新缓存"）。目录不存在时会自动创建。
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)  # 确保 cache/pkl/ 存在
    path = _resolve_path(name)
    safe_params = _to_numpy(params)               # 关键：cupy -> numpy
    with open(path, "wb") as f:
        # 使用最高协议，pickle 更快、文件更小
        pickle.dump(safe_params, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_params(name):
    """从 pkl 文件读取参数数组。

    Parameters
    ----------
    name : str
        缓存文件名，可带或不带 .pkl 后缀。

    Returns
    -------
    数组 / 数组列表 / 字典
        读出的参数。numpy 数组会自动转回当前后端
        （GPU 配置为 cupy，CPU 配置为 numpy），可直接喂给模型。

    Raises
    ------
    FileNotFoundError
        当缓存文件不存在时抛出。这里刻意不做"没有就用默认值代替"的兜底，
        让调用方明确知道缓存缺失，避免悄悄用错参数而不自知。

    Examples
    --------
    >>> try:
    ...     params = load_params('global_round10')
    ... except FileNotFoundError as e:
    ...     print('缓存不存在，需要先训练并保存：', e)
    """
    path = _resolve_path(name)
    if not path.exists():
        raise FileNotFoundError(
            "参数缓存不存在：%s。请先调用 save_params(params, name) 生成缓存。" % path
        )
    with open(path, "rb") as f:
        raw_params = pickle.load(f)
    return _to_proc(raw_params)                   # 关键：numpy -> 当前后端
