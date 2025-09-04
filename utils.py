import numpy as np

def calcular_pontos_3d(cfg, depth_m):
    """
    Calcula pontos 3D a partir das intrínsecas da câmera e um mapa de profundidade.

    Args:
        cfg (dict): Dicionário com as intrínsecas da câmera (de um JSON).
        depth_m (np.ndarray): Mapa de profundidade (H, W).

    Returns:
        np.ndarray: Array de pontos 3D (H, W, 3).
    """
    K = np.array(cfg["matrix"], dtype=np.float32)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    H, W = depth_m.shape[:2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    Z = depth_m
    X = (u - cx) / fx * Z
    Y = (v - cy) / fy * Z
    pts = np.stack([X, Y, Z], axis=-1)  # (H,W,3)
    return pts
