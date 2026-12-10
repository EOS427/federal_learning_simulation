from .load_toml import load_tool
from typing import Union,TYPE_CHECKING



def proc():
    """
    根据配置文件选择GPU或CPU对应库

    Returns
    -------
    cupy|numpy库
    """
    cfg = load_tool("GPU")
    use_gpu = bool(cfg.get("use_GPU", False)) if isinstance(cfg, dict) else bool(cfg)
    #返回空列表或布尔值，空列表变成false，布尔值变为true
    if use_gpu:
        try:
            import cupy#在函数中导入而不在开头导入，防止崩溃
            cupy.cuda.runtime.getDeviceCount()
            return cupy
        except Exception:
            pass

    import numpy#不使用GPU或加载失败时专用CPU
    return numpy


PROC=proc()


