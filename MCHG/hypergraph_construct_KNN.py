# 这段代码实现了几个与超图（Hypergraph）和图（Graph）构建相关的功能，
# 主要涉及通过 KNN（K 最近邻）算法构建超图的关联矩阵、计算样本之间的欧氏距离、合并特征矩阵以及生成加权图等操作。


import numpy as np
import torch
import math

# 计算欧氏距离（Eu_dis）
def Eu_dis(x):

    x = np.mat(x)

    aa = np.sum(np.multiply(x, x), 1)
    ab = x * x.T   # 计算样本之间的内积
    dist_mat = aa + aa.T - 2 * ab  # dist_mat：计算欧氏距离矩阵
    dist_mat[dist_mat < 0] = 0

    dist_mat = np.sqrt(dist_mat)   # 取平方根得到距离
    dist_mat = np.maximum(dist_mat, dist_mat.T)   # 确保距离矩阵对称
    return dist_mat

# 特征矩阵拼接，并根据需要对列进行归一化
def feature_concat(*F_list, normal_col=False):

    features = None   # 用于存储最终拼接后的特征矩阵
    for f in F_list:
        if f is not None and f != []:

            if len(f.shape) > 2:
                f = f.reshape(-1, f.shape[-1])

            if normal_col:
                f_max = np.max(np.abs(f), axis=0)
                f = f / f_max    # 归一化

            if features is None:
                features = f
            else:
                features = np.hstack((features, f))    # 使用 np.hstack() 沿着列方向拼接矩阵。
    if normal_col:
        features_max = np.max(np.abs(features), axis=0)
        features = features / features_max
    return features


# 超边矩阵拼接
def hyperedge_concat(*H_list):

    H = None
    for h in H_list:
        # if h is not None and h != []:
        if h is not None and len(h) != 0:
            # for the first H appended to fused hypergraph incidence matrix
            if H is None:
                H = h
            else:
                if type(h) != list:
                    H = np.hstack((H, h))
                else:
                    tmp = []
                    for a, b in zip(H, h):
                        tmp.append(np.hstack((a, b)))
                    H = tmp
    return H


# 从超边矩阵生成图
def generate_G_from_H(H, variable_weight=False):

    if type(H) != list:
        return _generate_G_from_H(H, variable_weight)
    else:
        G = []
        for sub_H in H:
            G.append(generate_G_from_H(sub_H, variable_weight))
        return G


# 实现了从超图的关联矩阵H生成超图的拉普拉斯矩阵G的功能
def _generate_G_from_H(H, variable_weight=False):

    H = np.array(H)     # 将输入的超图关联矩阵H转换为NumPy数组
    n_edge = H.shape[1]   # 获取超边的数量
    # the weight of the hyperedge
    W = np.ones(n_edge)  # 初始化一个权重数组 W，这里所有的超边的权重都设为 1，表示所有超边具有相同的权重。

    # 计算节点的度数和超边的度数
    DV = np.sum(H * W, axis=1)
    DE = np.sum(H, axis=0)

    # 计算节点度数和超边度数的倒数矩阵
    invDE = np.mat(np.diag(np.power(DE, -1)))
    DV2 = np.mat(np.diag(np.power(DV, -0.5)))

    W = np.mat(np.diag(W))  # 将超边权重 W 转换为对角矩阵。这是一个E×E的对角矩阵，所有对角线元素为 1。
    H = np.mat(H)
    HT = H.T   # 转置

    # 计算拉普拉斯矩阵
    if variable_weight:
        DV2_H = DV2 * H
        invDE_HT_DV2 = invDE * HT * DV2
        return DV2_H, W, invDE_HT_DV2
    else:
        G = DV2 * H * W * invDE * HT * DV2
        G = torch.Tensor(G)
        return G


# 基于距离矩阵构建超图的关联矩阵 H，主要通过 KNN算法连接样本点到超边。
def construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH=False, m_prob=1):
    # dis_mat：样本之间的距离矩阵；
    # k_neig：指定每个样本连接的最近邻居数；
    # is_probH：如果为 True，则使用概率式超图构建，边权重由高斯核函数计算；否则，采用普通超图，所有连接的超边权重均设为 1.0。
    # m_prob（默认 1）：在概率超图中控制高斯核函数的参数，决定权重的衰减程度。

    # 初始化超图关联矩阵
    n_obj = dis_mat.shape[0]
    n_edge = n_obj
    H = np.zeros((n_obj, n_edge))

    # 遍历每个样本点，为其创建超边
    for center_idx in range(n_obj):
        dis_mat[center_idx, center_idx] = 0
        dis_vec = dis_mat[center_idx]     # 获取当前点到所有点的距离向量
        nearest_idx = np.array(np.argsort(dis_vec)).squeeze()    # 按距离排序，获取最近邻索引
        avg_dis = np.average(dis_vec)       # 计算该点到其他点的平均距离
        if not np.any(nearest_idx[:k_neig] == center_idx):
            nearest_idx[k_neig - 1] = center_idx

        for node_idx in nearest_idx[:k_neig]:     # 遍历 k 个最近邻
            if is_probH:
                H[node_idx, center_idx] = np.exp(-dis_vec[0, node_idx] ** 2 / (m_prob * avg_dis) ** 2)   # 高斯权重
            else:
                H[node_idx, center_idx] = 1.0    # 普通超图，权重设为 1
    return H


# 这段代码基于 KNN（K 近邻）算法构建超图的关联矩阵H，并且支持多尺度超边的构建。
def construct_H_with_KNN(X, K_neigs, split_diff_scale=False, is_probH=False, m_prob=1):
    # X：输入特征矩阵，形状为 (num_samples, num_features)。
    # split_diff_scale（默认 False）： False：将不同尺度的超边合并成一个超图关联矩阵 H；True：将不同尺度的超边分开存储，返回多个超图 H 组成的列表。

    if len(X.shape) != 2:   # 确保X是二维矩阵
        X = X.reshape(-1, X.shape[-1])

    if type(K_neigs) == int:
        K_neigs = [K_neigs]   # 转化成列表

    dis_mat = Eu_dis(X)   # 计算X的欧几里得距离矩阵
    H = []    # 存储超图关联矩阵
    for k_neig in K_neigs:
        H_tmp = construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH, m_prob)

        if not split_diff_scale:
            H = hyperedge_concat(H, H_tmp)    # 合并不同K值下的超图
        else:
            H.append(H_tmp)     # 单独存储不同K近邻的超图

    return H
