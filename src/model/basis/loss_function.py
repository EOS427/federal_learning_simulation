from ...config.choose_proc import PROC



def cross_entropy_error(input,tag,is_one_hot=True):
    """
    交叉熵误差计算函数
    计算标签为one_hot或位置标签时的交叉熵误差

    Parameters
    ----------
    input：二维PROC数组,需要计算的数据
    tag：二维PROC数组，正确解标签
    is_one_hot：bool值，正确解标签是否为one_hot形式，false时为正确解位置数字标签

    Returns
    -------
    input的交叉熵误差

    """

    matrix_list=[input,tag]
    # 【修改说明】原代码写的是 matrix=PROC.reshape(1,-1)，这是把 PROC.reshape 当成
    # 无参函数调用，缺少“要 reshape 的数组”这个必填参数，会抛
    # AttributeError: 'int' object has no attribute 'reshape'（因为 -1 被当成了数组）。
    # 正确写法是对数组本身调用 .reshape(1,-1)，并把结果写回列表——
    # 否则只改了局部变量 matrix，matrix_list 里的原数组根本没被提升维度。
    for i,matrix in enumerate(matrix_list):
        if matrix.ndim==1:
            matrix_list[i]=matrix.reshape(1,-1)#保险，转一维为二维
    input,tag=matrix_list#把提升维度后的结果取回来，供下面计算使用

    batch_size=input.shape[0]#批大小

    if is_one_hot:
        loss=-PROC.sum(tag*PROC.log(input+1e-6),axis=0)/batch_size#1e-6避免出现零
    else:
        loss= -PROC.sum(PROC.log(input[PROC.arange(batch_size), tag] + 1e-7)) / batch_size
        #取出每个数字标签对应输入行的值进行计算

    return loss


