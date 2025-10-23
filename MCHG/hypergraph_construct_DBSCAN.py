# 1、2
from sklearn.cluster import DBSCAN
import numpy as np
import torch


# 计算欧氏距离矩阵
def Eu_dis(x):
    x = np.mat(x)
    aa = np.sum(np.multiply(x, x), 1)
    ab = x * x.T
    dist_mat = aa + aa.T - 2 * ab
    dist_mat[dist_mat < 0] = 0
    dist_mat = np.sqrt(dist_mat)
    dist_mat = np.maximum(dist_mat, dist_mat.T)
    return dist_mat


# 合并特征矩阵
def feature_concat(*F_list, normal_col=False):
    features = None
    for f in F_list:
        if f is not None and f != []:
            if len(f.shape) > 2:
                f = f.reshape(-1, f.shape[-1])
            if normal_col:
                f_max = np.max(np.abs(f), axis=0)
                f = f / f_max
            if features is None:
                features = f
            else:
                features = np.hstack((features, f))
    if normal_col:
        features_max = np.max(np.abs(features), axis=0)
        features = features / features_max
    return features


# 合并超边
def hyperedge_concat(*H_list):
    H = None
    for h in H_list:
        if h is not None and len(h) != 0:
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


# 从超图的关联矩阵生成图
def generate_G_from_H(H, variable_weight=False):
    if type(H) != list:
        return _generate_G_from_H(H, variable_weight)
    else:
        G = []
        for sub_H in H:
            G.append(generate_G_from_H(sub_H, variable_weight))
        return G


# 生成图的辅助函数
def _generate_G_from_H(H, variable_weight=False):
    H = np.array(H)
    n_edge = H.shape[1]
    W = np.ones(n_edge)
    DV = np.sum(H * W, axis=1)
    DE = np.sum(H, axis=0)
    invDE = np.mat(np.diag(np.power(DE, -1)))
    DV2 = np.mat(np.diag(np.power(DV, -0.5)))
    W = np.mat(np.diag(W))
    H = np.mat(H)
    HT = H.T

    if variable_weight:
        DV2_H = DV2 * H
        invDE_HT_DV2 = invDE * HT * DV2
        return DV2_H, W, invDE_HT_DV2
    else:
        G = DV2 * H * W * invDE * HT * DV2
        G = torch.Tensor(G)
        return G


# 使用DBSCAN构建超图
def construct_H_with_DBSCAN(X, eps=0.5, min_samples=5, is_probH=False):
    # 创建 DBSCAN 实例，确保 eps 是一个浮动数值
    db = DBSCAN(eps=eps, min_samples=min_samples)

    # 拟合数据并获取标签
    labels = db.fit_predict(X)  # 返回的 labels 是聚类的结果，其中 -1 表示噪声点

    # 如果需要的话，可以进一步处理聚类标签 labels
    # 构建超图等相关操作
    # 根据标签构建超图 H
    H = np.zeros((X.shape[0], X.shape[0]))  # 这是一个简单的例子，具体实现根据实际需要调整

    # 示例: 如果 is_probH 为 True，则生成加权超图
    if is_probH:
        for i in range(X.shape[0]):
            for j in range(X.shape[0]):
                if labels[i] == labels[j]:
                    H[i, j] = np.exp(-np.linalg.norm(X[i] - X[j]) ** 2 / (2 * eps ** 2))  # 例如高斯相似度
                else:
                    H[i, j] = 0
    else:
        # 无加权超图，直接使用标签来构建超图
        for i in range(X.shape[0]):
            for j in range(X.shape[0]):
                if labels[i] == labels[j]:
                    H[i, j] = 1  # 直接用1表示同一类的连通

    return H

# 构建超图并生成图（使用DBSCAN）
def constructHW_dbscan(X, eps=0.5, min_samples=5, is_probH=False):
    """使用DBSCAN构建超图并生成图"""

    # 使用DBSCAN构建超图的关联矩阵
    H = construct_H_with_DBSCAN(X, eps=eps, min_samples=min_samples, is_probH=is_probH)

    # 生成图
    G = generate_G_from_H(H)

    return G


# # 3、4
# from sklearn.cluster import DBSCAN
# from sklearn.metrics import silhouette_score
# import numpy as np
# import torch
#
#
# # 欧式距离矩阵计算
# def Eu_dis(x):
#     x = np.mat(x)
#     aa = np.sum(np.multiply(x, x), 1)
#     ab = x * x.T
#     dist_mat = aa + aa.T - 2 * ab
#     dist_mat[dist_mat < 0] = 0
#     dist_mat = np.sqrt(dist_mat)
#     dist_mat = np.maximum(dist_mat, dist_mat.T)
#     return dist_mat
#
#
# # 特征拼接
# def feature_concat(*F_list, normal_col=False):
#     features = None
#     for f in F_list:
#         if f is not None and f != []:
#             if len(f.shape) > 2:
#                 f = f.reshape(-1, f.shape[-1])
#             if normal_col:
#                 f_max = np.max(np.abs(f), axis=0)
#                 f = f / f_max
#             features = f if features is None else np.hstack((features, f))
#     if normal_col:
#         features_max = np.max(np.abs(features), axis=0)
#         features = features / features_max
#     return features
#
#
# # 超边拼接
# def hyperedge_concat(*H_list):
#     H = None
#     for h in H_list:
#         if h is not None and len(h) != 0:
#             if H is None:
#                 H = h
#             else:
#                 if type(h) != list:
#                     H = np.hstack((H, h))
#                 else:
#                     H = [np.hstack((a, b)) for a, b in zip(H, h)]
#     return H
#
#
# # 从超图关联矩阵生成图
# def generate_G_from_H(H, variable_weight=False):
#     if type(H) != list:
#         return _generate_G_from_H(H, variable_weight)
#     else:
#         return [generate_G_from_H(sub_H, variable_weight) for sub_H in H]
#
#
# def _generate_G_from_H(H, variable_weight=False):
#     H = np.array(H)
#     n_edge = H.shape[1]
#     W = np.ones(n_edge)
#     DV = np.sum(H * W, axis=1)
#     DE = np.sum(H, axis=0)
#     invDE = np.mat(np.diag(np.power(DE, -1)))
#     DV2 = np.mat(np.diag(np.power(DV, -0.5)))
#     W = np.mat(np.diag(W))
#     H = np.mat(H)
#     HT = H.T
#
#     if variable_weight:
#         DV2_H = DV2 * H
#         invDE_HT_DV2 = invDE * HT * DV2
#         return DV2_H, W, invDE_HT_DV2
#     else:
#         G = DV2 * H * W * invDE * HT * DV2
#         return torch.Tensor(G)
#
#
# # 自动搜索最优 DBSCAN 参数
# def find_best_dbscan_params(data, eps_values=[0.3, 0.5, 0.7], min_samples_values=[5, 10, 15]):
#     best_eps, best_min_samples = None, None
#     best_score = -1
#     for eps in eps_values:
#         for min_samples in min_samples_values:
#             clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(data)
#             labels = clustering.labels_
#             if len(set(labels)) > 1 and -1 not in set(labels):  # 排除只有1个簇或包含噪声的结果
#                 score = silhouette_score(data, labels)
#                 if score > best_score:
#                     best_score = score
#                     best_eps, best_min_samples = eps, min_samples
#     return (best_eps, best_min_samples) if best_eps is not None else (0.5, 10)
#
#
# # 构建超图 H（带可选加权）
# def construct_H_with_DBSCAN(X, eps=0.5, min_samples=5, is_probH=False):
#     db = DBSCAN(eps=eps, min_samples=min_samples)
#     labels = db.fit_predict(X)
#     H = np.zeros((X.shape[0], X.shape[0]))
#     for i in range(X.shape[0]):
#         for j in range(X.shape[0]):
#             if labels[i] == labels[j]:
#                 if is_probH:
#                     H[i, j] = np.exp(-np.linalg.norm(X[i] - X[j]) ** 2 / (2 * eps ** 2))
#                 else:
#                     H[i, j] = 1
#     return H
#
#
# # 自动搜索最优参数并构建图 G
# def constructHW_dbscan(X, auto_search=True, eps=0.5, min_samples=5, is_probH=False):
#     """
#     使用 DBSCAN 构建超图并生成图 G。
#     若 auto_search=True，则自动选择最优 eps 和 min_samples。
#     """
#     if auto_search:
#         eps, min_samples = find_best_dbscan_params(X)
#         print(f"[DBSCAN] 使用最优参数: eps={eps}, min_samples={min_samples}")
#
#     H = construct_H_with_DBSCAN(X, eps=eps, min_samples=min_samples, is_probH=is_probH)
#     G = generate_G_from_H(H)
#     return G
