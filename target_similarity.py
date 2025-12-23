import numpy as np
data1 = np.load('cluster_outputs/drive_stage1_k3_centroids.npy')
data2 = np.load('cluster_outputs/사인_stage1_k2_centroids.npy')

def cosine_matrix(A, B):
    # A: (m,d), B:(n,d)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T

M = cosine_matrix(data1, data2)
print(M)

