import os
import open3d as o3d
import cv2
import numpy as np
import json

from depth_map import img_to_depth
from segment_room_layout import segment_layout
from utils import calcular_pontos_3d, calculate_intrinsic_matrix

# Path to the image
image_path = 'imgs/WIN_20250402_10_21_51_Pro.jpg'

# 1) Carrega intrínsecas do JSON
with open("poly_config.json", "r") as f:
    cfg = json.load(f)

# Read the image using OpenCV
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError("Imagem de teste não encontrada!")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_layout_seg = segment_layout(img)

img_depth = img_to_depth(img)

cv2.imwrite('results/img_rgb.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
seg_color = cv2.applyColorMap(
    (img_layout_seg * 50).astype('uint8'), cv2.COLORMAP_VIRIDIS)
cv2.imwrite('results/img_layout_seg.png', seg_color)
img_depth_m = img_depth.astype(np.float32).copy()  # mantém em metros (ou relativo do DA2)
viz = (img_depth_m - np.nanmin(img_depth_m)) / (np.nanmax(img_depth_m) - np.nanmin(img_depth_m) + 1e-9)
cv2.imwrite('results/img_depth_viz.png', (viz * 255).astype(np.uint8))  # só visual

print('Imagens salvas em results/')

# ---------------------------------------------------------------------

# 0) NÃO use o depth normalizado para cálculo (use metros do DAv2 metric).
depth_m = img_depth.astype(np.float32).copy()

# 1) Carrega intrínsecas do JSON
with open("poly_config.json", "r") as f:
    cfg = json.load(f)

image_height, image_width = img.shape[:2]

if cfg["focal_length"] == 0 or cfg["sensor_height"] == 0 or cfg["sensor_width"] == 0:
    K = np.array(cfg["matrix"], dtype=np.float32)
else:
    K = calculate_intrinsic_matrix(cfg, image_width, image_height)

fx, fy = float(K[0, 0]), float(K[1, 1])
cx, cy = float(K[0, 2]), float(K[1, 2])

H, W = depth_m.shape[:2]
u, v = np.meshgrid(np.arange(W), np.arange(H))
Z = depth_m
X = (u - cx) / fx * Z
Y = (v - cy) / fy * Z
pts = np.stack([X, Y, Z], axis=-1)  # (H,W,3)

# # ---------------------------------------------------------------------

# IDs do seu segmentador:
LABELS = {"front": 1, "left": 2, "right": 3, "floor": 4, "ceiling": 5}

# 0) Garantir que máscara e depth têm o mesmo tamanho
Hd, Wd = depth_m.shape[:2]
Hs, Ws = img_layout_seg.shape[:2]
if (Hd, Wd) != (Hs, Ws):
    img_layout_seg = cv2.resize(
        img_layout_seg, (Wd, Hd), interpolation=cv2.INTER_NEAREST)

# --- helpers ---------------------------------------------------------------


def morph_mask(m_uint8, k=7, it=2):
    if m_uint8.sum() == 0:
        return None
    mk = cv2.morphologyEx(m_uint8, cv2.MORPH_CLOSE,
                          np.ones((k, k), np.uint8), iterations=it)
    return mk if mk.sum() > 0 else None


def clean_points(P, clip=(0.01, 0.99)):
    P = P[np.isfinite(P).all(axis=1)]
    if P.shape[0] > 1200:
        z = P[:, 2]
        ql, qh = np.quantile(z, clip)
        P = P[(z >= ql) & (z <= qh)]
    return P


def fit_plane_svd(P):
    # n·x + d = 0, ||n||=1
    C = P.mean(axis=0)
    Q = P - C
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    n = Vt[-1]
    n = n / (np.linalg.norm(n) + 1e-9)
    d = -float(n @ C)
    return n, d


def robust_fit_plane(P, it=4, delta=0.02):
    n, d = fit_plane_svd(P)
    for _ in range(it):
        dist = np.abs(P @ n + d)
        m = np.median(dist)
        keep = dist < (m + delta)
        if keep.sum() < 80:
            break
        n, d = fit_plane_svd(P[keep])
    return n, d


def refit_d_with_fixed_normal(P, n_fix):
    n_fix = n_fix / (np.linalg.norm(n_fix) + 1e-9)
    d = -float((P @ n_fix).mean())
    return n_fix, d


def _normalize(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-9)


def snap_manhattan(normals):
    """
    Garante:
      • up do chão (≈ +Y),
      • eixo X para (left/right) com sinais opostos,
      • eixo Z para (front).
    Evita left == front após o snap (causa matriz singular).
    """
    # 1) up a partir do chão
    up = normals["floor"]
    if up[1] < 0:
        up = -up
    up = _normalize(up)

    def hproj(n):  # componente horizontal (remove up)
        n = _normalize(n)
        return _normalize(n - (n @ up) * up)

    l = hproj(normals["left"])
    r = hproj(normals["right"])
    f = hproj(normals["front"])

    # 2) alinhar left/right para serem opostos
    if l @ r > 0:
        r = -r
    x_axis = l - r
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = l
    x_axis = _normalize(x_axis)

    # 3) eixo Z: componente de 'f' ortogonal a X; fallback se degenerar
    z_axis = f - (f @ x_axis) * x_axis
    if np.linalg.norm(z_axis) < 1e-6:
        z_axis = np.cross(up, x_axis)
    z_axis = _normalize(z_axis)

    # re-ortonormaliza (x, up, z)
    x_axis = _normalize(np.cross(z_axis, up))
    z_axis = _normalize(np.cross(x_axis, up))

    # 4) mapear cada parede a X/Z com sinais coerentes
    def choose_axis(n):
        v = hproj(n)
        sx = float(v @ x_axis)
        sz = float(v @ z_axis)
        if abs(sx) >= abs(sz):
            return ("x", np.sign(sx))
        else:
            return ("z", np.sign(sz))

    ax_left,  s_left = choose_axis(normals["left"])
    ax_right, s_right = choose_axis(normals["right"])
    ax_front, s_front = choose_axis(normals["front"])

    # força regras finais
    if ax_left != "x":
        ax_left, s_left = ("x", 1.0 if (
            normals["left"] @ x_axis) >= 0 else -1.0)
    if ax_right != "x":
        ax_right, s_right = ("x", -1.0 if s_left > 0 else 1.0)
    if np.sign(s_left) == np.sign(s_right):
        s_right = -s_left
    if ax_front != "z":
        ax_front, s_front = ("z", 1.0 if (
            normals["front"] @ z_axis) >= 0 else -1.0)

    snapped = {
        "floor":   up,
        "ceiling": -up,
        "left":     x_axis * s_left,
        "right": -x_axis * s_left,  # oposto garantido
        "front":    z_axis * s_front,
    }
    return snapped


def inter3_safe(n1, d1, n2, d2, n3, d3, eps=1e-6):
    N = np.stack([n1, n2, n3], axis=0)
    det = np.linalg.det(N)
    b = -np.array([d1, d2, d3], dtype=float)
    if abs(det) < eps:
        # Quase singular -> resolve em mínimos quadrados (evita crash; bom para depuração)
        x, *_ = np.linalg.lstsq(N, b, rcond=None)
        # print("[warn] inter3_safe: matriz quase singular (det≈0). Verifique o snap/planos.")
        return x
    return np.linalg.solve(N, b)



# --- 1) ajustar os 5 planos (SVD robusto) -----------------------------------
planes_raw = {}
normals_raw = {}
for name, lid in LABELS.items():
    m = (img_layout_seg == lid).astype(np.uint8)
    m = morph_mask(m, k=7, it=2)
    if m is None or m.sum() < 150:
        raise ValueError(f"Máscara pequena para '{name}' (ID={lid}).")
    P = pts[m.astype(bool)]
    P = clean_points(P)
    if P.shape[0] < 80:
        raise ValueError(f"Poucos pontos válidos para '{name}'.")
    n, d = robust_fit_plane(P)
    # normaliza convenções básicas: chão aponta para +Y; paredes ~ horizontais (|ny| pequeno)
    if name == "floor" and n[1] < 0:
        n, d = -n, -d
    planes_raw[name] = (n, d)
    normals_raw[name] = n
    print(f"[{name.upper()}] n={n}, d={d:.4f}")

# --- 2) Manhattan snap e refit de 'd' com normal fixa ------------------------
normals_snap = snap_manhattan(normals_raw)
planes = {}
for name, lid in LABELS.items():
    m = (img_layout_seg == lid)
    P = pts[m]
    P = clean_points(P)
    n_fix, d_fix = refit_d_with_fixed_normal(P, normals_snap[name])
    planes[name] = (n_fix, d_fix)

print("\n[Manhattan] normais travadas:")
for k, (n, d) in planes.items():
    print(f"  {k:7s} -> n={np.round(n, 4)}, d={d:.4f}")

# --- 3) vértices do retângulo frontal e métricas -----------------------------
floor = planes["floor"]
ceiling = planes["ceiling"]
left = planes["left"]
right = planes["right"]
front = planes["front"]

v_FLF = inter3_safe(floor[0], floor[1], left[0],  left[1],  front[0], front[1])
v_FRF = inter3_safe(floor[0], floor[1], right[0], right[1], front[0], front[1])
v_CLF = inter3_safe(ceiling[0], ceiling[1], left[0],
                    left[1],  front[0], front[1])
v_CRF = inter3_safe(ceiling[0], ceiling[1], right[0],
                    right[1], front[0], front[1])


# largura (entre left/right na parede frontal)
width_m = np.linalg.norm(v_FRF - v_FLF)
height_m = np.linalg.norm(v_CLF - v_FLF)   # pé-direito (chão→teto)
dist_cam_to_front_m = abs(
    front[1]) / (np.linalg.norm(front[0]) + 1e-9)  # se câmera na origem

print("\n[MÉTRICAS]")
print(f"  largura (wall front) ≈ {width_m:.3f} m")
print(f"  altura  (floor→ceiling) ≈ {height_m:.3f} m")
print(f"  câmera → parede frontal ≈ {dist_cam_to_front_m:.3f} m")

# (opcional) cheque ortogonalidade após snap


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9), -1, 1)))


print("\n[Ortogonalidade (°) — ideal ~90°]")
print(
    f"  floor ⟂ front:  {angle_deg(planes['floor'][0], planes['front'][0]):.2f}")
print(
    f"  floor ⟂ left:   {angle_deg(planes['floor'][0], planes['left'][0]):.2f}")
print(
    f"  floor ⟂ right:  {angle_deg(planes['floor'][0], planes['right'][0]):.2f}")
print(
    f"  left  ⟂ right:  {angle_deg(planes['left'][0], planes['right'][0]):.2f}")
print(
    f"  left  ⟂ front:  {angle_deg(planes['left'][0], planes['front'][0]):.2f}")
print(
    f"  right ⟂ front:  {angle_deg(planes['right'][0], planes['front'][0]):.2f}")


# ================= AJUSTE DE ESCALA GLOBAL (opcional, mas recomendado) =================
# Se a altura estiver irreal (ex.: 5.27 m), fixe um alvo (ex.: 2.70 m) e escale os 'd'.
TARGET_H = 2.70  # <- coloque a altura desejada da sua cena (pé-direito)
s = TARGET_H / max(height_m, 1e-9)
print(f"\n[escala] fator global s = {s:.4f}  (altura alvo = {TARGET_H:.2f} m)")

# Escale apenas os termos 'd' (normais permanecem unitárias)
planes_scaled = {name: (n, d*s) for name, (n, d) in planes.items()}

# Recalcule vértices com a cena escalada
floor_s, ceiling_s = planes_scaled["floor"], planes_scaled["ceiling"]
left_s,  right_s,   front_s = planes_scaled["left"], planes_scaled["right"], planes_scaled["front"]

v_FLF_s = inter3_safe(floor_s[0], floor_s[1],
                      left_s[0],  left_s[1],  front_s[0], front_s[1])
v_FRF_s = inter3_safe(floor_s[0], floor_s[1],
                      right_s[0], right_s[1], front_s[0], front_s[1])
v_CLF_s = inter3_safe(ceiling_s[0], ceiling_s[1],
                      left_s[0],  left_s[1],  front_s[0], front_s[1])
v_CRF_s = inter3_safe(ceiling_s[0], ceiling_s[1],
                      right_s[0], right_s[1], front_s[0], front_s[1])

width_m_adj = np.linalg.norm(v_FRF_s - v_FLF_s)
height_m_adj = np.linalg.norm(v_CLF_s - v_FLF_s)
dist_cam_to_front_m_adj = abs(front_s[1]) / (np.linalg.norm(front_s[0]) + 1e-9)

print("\n[MÉTRICAS AJUSTADAS]")
print(f"  largura (wall front) ≈ {width_m_adj:.3f} m")
print(
    f"  altura  (floor→ceiling) ≈ {height_m_adj:.3f} m  (alvo {TARGET_H:.2f} m)")
print(f"  câmera → parede frontal ≈ {dist_cam_to_front_m_adj:.3f} m")

# (opcional) salve os planos escalados para reutilizar na próxima etapa (malha/GLB)
planes_final = planes_scaled

# ---------------------------------------------------------------------