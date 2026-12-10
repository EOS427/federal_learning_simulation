from ..data.mnist.mnist_excluding import load_mnist_excluding
from .sampling import sampling_without_replacement,sampling_with_replacement


def generate_Non_LLD_MNIST_data(client_num,size,without_replacement=True):
    """
    抽取生成等量MNIST数据

    Parameters
    ----------
    client_num:int，客户数量
    size：int，单次抽取数量
    without_replacement：bool，是否不放回

    Returns
    -------
    data_tag_list:list,数据和正确解标签装入列表后装入的列表
    """

    opr_list=[0,1,2,3,4,5,6,7,8,9]

    if without_replacement:
        smp_list=sampling_without_replacement(opr_list,size,client_num)
    else:
        smp_list=sampling_with_replacement(opr_list,size,client_num)

    data_tag_list=[]
    for smp in smp_list:
        (x_train, t_train), (x_val, t_val) = load_mnist_excluding(smp)
        data_tag_list.append([x_train,t_train])

    return data_tag_list









def main():
    print(generate_Non_LLD_MNIST_data(3,3))

if __name__=="__main__":
    main()