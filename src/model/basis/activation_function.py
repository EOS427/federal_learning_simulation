from ...config.choose_proc import PROC



def softmax(input):
    """
    softmax函数

    Parameters
    ----------
    input:二维proc数组

    Returns
    -------
    函数处理后的二维proc数组
    """

    if input.ndim==1:#保险，改一维为二维
        input=input.reshape(1,-1)#-1自动推理维度

    # 【修改说明】原实现有两个问题，任一都会让训练直接崩溃或结果错误：
    #   1) 形状不匹配：PROC.sum(input,axis=1) 把 (N,O) 压成 (N,)，再拿 (N,O) 去除
    #      一个 (N,) 无法广播（ValueError: shapes (8,10) (8,)），必须 keepdims=True
    #      让分母保持 (N,1) 才能按行广播。
    #   2) 数学错误：softmax 的定义是 exp(x_i) / Σ_j exp(x_j)，
    #      而原来写成 exp(x)/exp(Σx)，等于 exp(x−Σx)，并不是 softmax。
    # 这里改为标准且数值稳定的写法：先减去每行最大值（防止 exp 溢出），
    # 再用按行求和（keepdims=True）做分母。
    shifted = input - PROC.max(input, axis=1, keepdims=True)   # 数值稳定：减行最大值
    exp_x = PROC.exp(shifted)
    return exp_x / PROC.sum(exp_x, axis=1, keepdims=True)      # 按行归一化，形状仍为 (N,O)



def ReLU(input):
    """
    ReLU函数

    Parameters
    ----------
    input：二维proc数组

    Returns
    -------
    二维proc数组,经函数处理的数据
    """

    if input.ndim==1:#保险，改一维为二维
        input=input.reshape(1,-1)#-1自动推理维度

    return PROC.maximum(0,input)