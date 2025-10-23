import numpy as np
import torch
from sklearn_extra.cluster import KMedoids

# 计算欧氏距离（Euclidean distance）
def Eu_dis(x):
    x = np.asarray(x)
    aa = np.sum(np.square(x), axis=1, keepdims=True)  # shape: (n, 1)
    ab = np.dot(x, x.T)                                # shape: (n, n)
    dist_mat = aa + aa.T - 2 * ab                      # shape: (n, n)
    dist_mat[dist_mat < 0] = 0                         # 防止负数
    dist_mat = np.sqrt(dist_mat)
    dist_mat = np.maximum(dist_mat, dist_mat.T)        # 保证对称性
    return dist_mat

# 特征拼接（可选列归一化）
def feature_concat(*F_list, normal_col=False):
    features = None
    for f in F_list:
        if f is not None and f != []:
            if len(f.shape) > 2:
                f = f.reshape(-1, f.shape[-1])
            if normal_col:
                f_max = np.max(np.abs(f), axis=0)
                f_max[f_max == 0] = 1  # 防止除以零
                f = f / f_max
            if features is None:
                features = f
            else:
                features = np.hstack((features, f))
    if normal_col:
        features_max = np.max(np.abs(features), axis=0)
        features_max[features_max == 0] = 1
        features = features / features_max
    return features

# 超边拼接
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

# 从 H 生成 G（支持多尺度）
def generate_G_from_H(H, variable_weight=False):
    if type(H) != list:
        return _generate_G_from_H(H, variable_weight)
    else:
        G = []
        for sub_H in H:
            G.append(generate_G_from_H(sub_H, variable_weight))
        return G

# 从 H 生成 G（单一 H）
def _generate_G_from_H(H, variable_weight=False):
    H = np.asarray(H)
    n_edge = H.shape[1]
    W = np.ones(n_edge)
    DV = np.sum(H * W, axis=1)  # shape: (n,)
    DE = np.sum(H, axis=0)      # shape: (e,)

    invDE = np.diag(np.power(DE, -1, where=DE != 0))
    DV2 = np.diag(np.power(DV, -0.5, where=DV != 0))
    W_diag = np.diag(W)

    if variable_weight:
        DV2_H = DV2 @ H
        invDE_HT_DV2 = invDE @ H.T @ DV2
        return DV2_H, W_diag, invDE_HT_DV2
    else:
        G = DV2 @ H @ W_diag @ invDE @ H.T @ DV2
        G = torch.Tensor(G)
        return G

# 单尺度 K-Medoids 关联矩阵构造
def construct_H_with_kmedoids(X, n_clusters, is_probH=False, m_prob=1):
    n_obj = X.shape[0]
    dis_mat = Eu_dis(X)
    model = KMedoids(n_clusters=n_clusters, metric="precomputed", init='k-medoids++', random_state=0)
    model.fit(dis_mat)
    medoids = model.medoid_indices_
    labels = model.labels_

    H = np.zeros((n_obj, n_clusters))
    for cluster_idx in range(n_clusters):
        center_idx = medoids[cluster_idx]
        members = np.where(labels == cluster_idx)[0]
        avg_dis = np.average(dis_mat[center_idx])

        for node_idx in members:
            if is_probH:
                H[node_idx, cluster_idx] = np.exp(-dis_mat[center_idx, node_idx] ** 2 / (m_prob * avg_dis) ** 2)
            else:
                H[node_idx, cluster_idx] = 1.0
    return H

# 多尺度 K-Medoids 超图构造
def construct_H_with_kmedoids_multi(X, cluster_list, split_diff_scale=False, is_probH=False, m_prob=1):
    if len(X.shape) != 2:
        X = X.reshape(-1, X.shape[-1])
    if isinstance(cluster_list, int):
        cluster_list = [cluster_list]

    H = []
    for n_clusters in cluster_list:
        H_tmp = construct_H_with_kmedoids(X, n_clusters, is_probH=is_probH, m_prob=m_prob)
        if not split_diff_scale:
            H = hyperedge_concat(H, H_tmp)
        else:
            H.append(H_tmp)
    return H
