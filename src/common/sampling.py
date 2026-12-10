import random


def sampling_without_replacement(opr_list,size,times):
    """
    不放回随机取样

    Parameters
    ----------
    opr_list：list，待取样列表
    size：int，每次取样样本大小
    times:int,取样次数

    Returns
    -------
    smp_list:list,样本列表
    """

    # 【修正】原写法 not isinstance(size,int) and size<=0 用了 and，
    # size 只要不是 int（如 3.5），and 的后半句 size<=0 又为 False，
    # 整个条件恒为 False，非法参数会被悄悄放过；应为 or。
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("总取样量非正整数")
    if not isinstance(times, int) or isinstance(times, bool) or times < 0:
        raise ValueError("取样次数非负整数")
    if size * times > len(opr_list):
        raise ValueError("总取样量越界")

    smp_list=[]
    for time in range(times):
        sample=random.sample(opr_list,size)
        smp_list.append(sample)

    return smp_list



def sampling_with_replacement(opr_list,size,times):
    """
    放回的随机取样

    Parameters
    ----------
    opr_list：list，待取样列表
    size：int，每次取样样本大小
    times:int,取样次数

    Returns
    -------
    smp_list:list,样本列表
    """

    # 【修正】有放回采样允许 size > len(opr_list)（同一个元素可被多次抽到），
    # 原来的越界判断是错的；同样把 and 改为 or 才能拦住非法 size。
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("总取样量非正整数")
    if not isinstance(times, int) or isinstance(times, bool) or times < 0:
        raise ValueError("取样次数非负整数")

    smp_list = []
    for time in range(times):
        sample = random.choices(opr_list, k=size)
        smp_list.append(sample)

    return smp_list