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


def calculate_intrinsic_matrix(config, image_width, image_height):
    """Calculates the intrinsic matrix of the camera.

        Args:
            config (dict): Camera config data.
            image_width (int): Width of the image in pixels.
            image_height (int): Height of the image in pixels.

        Returns:
            numpy.ndarray: The 3x3 intrinsic matrix.
        """
    # Extract parameters from the configuration
    sensor_width = config["sensor_width"]
    sensor_height = config["sensor_height"]
    focal_length = config["focal_length"]

    print(sensor_width, sensor_height, focal_length)

    # Calculate focal lengths in pixels
    fx = (focal_length / sensor_width) * image_width
    fy = (focal_length / sensor_height) * image_height

    # Extract the principal point (cx, cy)
    cx = image_width / 2
    cy = image_height / 2

    # Construct the intrinsic matrix
    intrinsic_matrix = np.array([
        [fx, 0,  cx],
        [0,  fy, cy],
        [0,  0,  1]
    ], dtype=np.float32)

    return intrinsic_matrix
