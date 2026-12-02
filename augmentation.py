"""
augmentation.py — Augmentations PyTorch qui transforment les images du dataset en images
semblables à celles de la caméra QQVGA de la board (160x120, monochrome, pleine plage 0-255).

Calibré sur 7 vidéos d'étalonnage (4378 frames). Fichier autonome : numpy + opencv + torch
(+ torchvision >= 0.16 pour les transforms v2 avec boîtes/masques).

Deux niveaux :
  * partie FIXE (train ET val) : gris, 160x120, flou optique, vignettage, tonalité, noir ~10, saturation 255.
    C'est le format du domaine cible : le modèle ne verra jamais autre chose en inférence.
  * partie ALÉATOIRE (train seulement) : exposition, saturation, bougé, halo, bruit, compression.

Usage rapide — classification :
    from augmentation import build_transforms
    train_tf = build_transforms(train=True)
    val_tf   = build_transforms(train=False)
    ds = torchvision.datasets.ImageFolder("data/train", transform=train_tf)
    loader = DataLoader(ds, batch_size=64, num_workers=4, shuffle=True)
    # -> tenseurs float32 (1, 120, 160) normalisés avec les stats de la vraie caméra

Usage — détection / segmentation (torchvision.transforms.v2, boîtes et masques suivent) :
    tf = build_transforms(train=True, task="detection")
    img, target = tf(img, target)   # target["boxes"] = tv_tensors.BoundingBoxes(...), target["masks"] = tv_tensors.Mask(...)

Aperçu visuel :
    python augmentation.py chemin/vers/images --n 8 --out apercu.png
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

# ----------------------------------------------------------------------------- stats caméra mesurées
CAM_W, CAM_H = 160, 120
# moyenne / écart-type des pixels des vraies frames (pleine plage) -> normalisation d'entrée du réseau
CAM_MEAN = 99.2 / 255.0
CAM_STD = 71.6 / 255.0
# Consigne d'auto-exposition : moyenne des frames réelles SANS source lumineuse (<2 % de pixels saturés,
# 374 frames ; quantiles 2..98 %). Médiane 94. Quand des fenêtres/lampes saturent, l'AE les compte
# à moitié et assombrit le reste (mesuré : moyenne des pixels non saturés 94 -> 79 quand 15 % saturent).
_AE_SETPOINT_BANK = np.array([
    52.3, 72.5, 81.9, 82.2, 84.8, 86.3, 87.0, 87.5, 88.0, 88.6, 89.5, 90.7, 90.9, 91.7, 92.0, 92.2, 92.9,
    93.1, 93.3, 93.5, 93.7, 93.9, 94.0, 94.3, 94.5, 94.8, 94.9, 95.2, 95.5, 95.6, 96.0, 96.4, 96.8, 97.2,
    97.8, 98.4, 99.1, 99.2, 99.5, 99.8, 99.9, 100.5, 100.9, 101.6, 104.1, 104.7, 104.9, 105.7, 106.0],
    np.float32)


# ----------------------------------------------------------------------------- simulateur
@dataclass
class CameraSim:
    """Image (uint8 HxW ou HxWx3 RGB) -> image caméra uint8 (H', W').

    Les opérations sont photométriques (aucun pixel ne bouge) sauf le resize final optionnel.
    Les plages (a, b) sont tirées uniformément à chaque appel ; mettre a == b pour figer.
    """
    out_size: tuple[int, int] | None = (CAM_W, CAM_H)  # (W, H) ; None = garder la taille

    # Sources lumineuses : seuls les pixels quasi blancs DANS LA SOURCE (fenêtres, lampes, ciel) sont
    # ré-étendus au-delà du blanc et saturent. Une image sans zone quasi blanche ne sature pas,
    # exactement comme la caméra (scènes sans lumière directe : ~0 % de pixels saturés).
    p_highlight_expand: float = 1.0
    highlight_knee: tuple[float, float] = (0.94, 0.98)     # valeur source (0-1) au-delà de laquelle on étend
    highlight_lmax: tuple[float, float] = (2.0, 16.0)      # luminance relative du blanc source, log-uniforme
    highlight_area_full: float = 0.10   # zone quasi blanche <= 10 % de l'image : expansion complète
    highlight_area_none: float = 0.30   # >= 30 % : aucune expansion (surface claire)
    # Auto-exposition : vise la consigne mesurée (médiane 94) ; les zones saturées comptent avec ce poids
    ae_random_target: bool = True
    ae_fixed_target: float = 94.0
    ae_highlight_weight: float = 0.5
    ae_jitter_dn: float = 4.0
    p_ae_outlier: float = 0.03                             # transitoires d'AE (sur/sous-exposition)
    # garde-fou : au plus cette fraction des pixels sous le genou (peau, mains, vêtements) peut saturer.
    max_midtone_clip: float = 0.01
    # vignettage : coin mesuré ~0.64 (0.5-0.9 selon les vidéos), centre ~4 px plus bas
    vignette_corner: tuple[float, float] = (0.5, 0.85)
    vignette_center_jitter: float = 0.05
    # optique : ESF mesurée ≈ gaussienne sigma ≈ 1 px à 160x120, pas de sharpening
    blur_sigma: tuple[float, float] = (0.8, 1.5)
    p_motion_blur: float = 0.25
    motion_len: tuple[int, int] = (3, 7)
    # halo autour des zones saturées
    p_bloom: float = 0.5
    bloom_sigma: tuple[float, float] = (2.0, 6.0)
    bloom_strength: tuple[float, float] = (0.05, 0.25)
    # bruit (DN) ; mesuré ~0.6-1.4 DN (minorant : la vidéo était compressée)
    read_noise_dn: tuple[float, float] = (0.6, 1.8)
    shot_noise_dn_at_white: tuple[float, float] = (0.6, 2.4)
    p_row_noise: float = 0.2
    row_noise_dn: float = 0.6
    # tonalité : noir p0.5 médian 10, saturation nette à 255 ; exposant calé sur les frames réelles sans lumière directe
    black_level: tuple[float, float] = (4.0, 16.0)
    white_level: tuple[float, float] = (255.0, 255.0)
    gamma: tuple[float, float] = (0.8, 1.1)
    contrast_s: tuple[float, float] = (0.0, 0.2)
    # compression (proxy du H.264) — mettre p_jpeg=0 si le NPU reçoit les frames brutes du capteur
    p_jpeg: float = 0.6
    jpeg_quality: tuple[int, int] = (40, 85)

    seed: int | None = None
    _rng: np.random.Generator | None = field(default=None, init=False, repr=False)
    _pid: int = field(default=-1, init=False, repr=False)

    # -------------------------------------------------------------- presets
    @classmethod
    def fixed(cls, **kw) -> "CameraSim":
        """Partie déterministe seulement (validation / test) : valeurs médianes mesurées."""
        base = dict(
            p_highlight_expand=1.0, highlight_knee=(0.96, 0.96), highlight_lmax=(5.0, 5.0),
            ae_random_target=False, ae_fixed_target=94.0, p_ae_outlier=0.0,
            vignette_corner=(0.67, 0.67), vignette_center_jitter=0.0,
            blur_sigma=(1.0, 1.0), p_motion_blur=0.0,
            p_bloom=0.0, read_noise_dn=(0.0, 0.0), shot_noise_dn_at_white=(0.0, 0.0), p_row_noise=0.0,
            black_level=(10.0, 10.0), gamma=(0.95, 0.95), contrast_s=(0.1, 0.1), p_jpeg=0.0,
        )
        base.update(kw)
        return cls(**base)

    # -------------------------------------------------------------- rng sûr avec DataLoader(num_workers>0)
    @property
    def rng(self) -> np.random.Generator:
        # chaque worker est un processus forké avec une COPIE du générateur -> mêmes tirages partout.
        # On re-seed dès qu'on change de processus, à partir de la graine torch du worker
        # (différente par worker ET par epoch).
        pid = os.getpid()
        if self._rng is None or pid != self._pid:
            s = self.seed
            try:
                import torch
                info = torch.utils.data.get_worker_info()
                if info is not None:
                    s = info.seed if self.seed is None else self.seed + info.id
            except Exception:
                pass
            self._rng = np.random.default_rng(None if s is None else s % (2 ** 63))
            self._pid = pid
        return self._rng

    def _u(self, r):
        return float(self.rng.uniform(*r)) if r[0] != r[1] else float(r[0])

    # -------------------------------------------------------------- briques
    @staticmethod
    def _tone(lin, gexp, s, black, white):
        y = np.clip(lin, 0.0, 1.0) ** gexp
        if s > 0:
            y = (1 - s) * y + s * (0.5 - 0.5 * np.cos(np.pi * y))
        return black + (white - black) * y

    def _ae_gain(self, lin, tone_args) -> float:
        if not self.ae_random_target:
            target = self.ae_fixed_target
        elif self.rng.random() < self.p_ae_outlier:
            target = float(self.rng.uniform(40, 180))
        else:
            target = float(self.rng.choice(_AE_SETPOINT_BANK)) + self.rng.normal(0, self.ae_jitter_dn)
        small = cv2.resize(lin, (40, 30), interpolation=cv2.INTER_AREA)
        lo, hi = -10.0, 10.0  # recherche dichotomique du gain (en EV)
        for _ in range(14):
            mid = (lo + hi) / 2
            v = small * 2.0 ** mid
            wgt = np.where(v >= 1.0, self.ae_highlight_weight, 1.0)
            metered = float((self._tone(v, *tone_args) * wgt).sum() / wgt.sum())
            if metered < target:
                lo = mid
            else:
                hi = mid
        return 2.0 ** ((lo + hi) / 2)

    def _vignette(self, h, w):
        corner = self._u(self.vignette_corner)
        j = self.vignette_center_jitter
        cx = (w - 1) / 2 * (1 + (self.rng.uniform(-j, j) if j else 0))
        cy = (h - 1) / 2 * (1 + (self.rng.uniform(-j, j) if j else 0) + 0.07)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        r = np.hypot(xx - cx, yy - cy) / np.hypot((w - 1) / 2, (h - 1) / 2)
        a = 0.08 * (corner - 1)
        b = (corner - 1) - a
        return np.clip(1 + a * r ** 2 + b * r ** 4, 0.2, 1.0)

    def _motion_kernel(self):
        L = int(self.rng.integers(self.motion_len[0], self.motion_len[1] + 1))
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1
        M = cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), self.rng.uniform(0, 180), 1)
        k = cv2.warpAffine(k, M, (L, L))
        return k / max(k.sum(), 1e-6)

    # -------------------------------------------------------------- appel
    def __call__(self, img: np.ndarray) -> np.ndarray:
        img = np.asarray(img)
        if img.dtype != np.uint8:
            img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        if img.ndim == 3:
            img = img[..., 0] if img.shape[2] == 1 else cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
        if self.out_size is not None and (img.shape[1], img.shape[0]) != tuple(self.out_size):
            img = cv2.resize(img, tuple(self.out_size), interpolation=cv2.INTER_AREA)
        h, w = img.shape
        scale = w / CAM_W  # paramètres spatiaux exprimés à 160x120

        x = img.astype(np.float32) / 255.0
        lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)  # sRGB -> linéaire

        kn = self._u(self.highlight_knee)
        midtone = x < kn  # pixels qui ne sont pas des hautes lumières dans la source
        if self.rng.random() < self.p_highlight_expand:
            lo, hi = self.highlight_lmax
            lmax = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))) if lo != hi else lo
            lk = kn / 12.92 if kn <= 0.04045 else ((kn + 0.055) / 1.055) ** 2.4  # genou en linéaire
            # sélection lissée : évite les contours en escalier dus aux blocs JPEG de la source
            ls = cv2.GaussianBlur(lin, (0, 0), 1.5 * scale)
            t = np.clip((ls - lk) / (1.0 - lk), 0.0, 1.0)
            # une grande zone brûlée est une surface claire (mur, drap), pas une source de lumière :
            # dans les vidéos, les sources saturées couvrent rarement plus de 15 % de l'image.
            area = float((cv2.GaussianBlur(x, (0, 0), 1.5 * scale) >= 0.94).mean())  # seuil fixe
            a0, a1 = self.highlight_area_full, self.highlight_area_none
            lmax = 1.0 + (lmax - 1.0) * float(np.clip((a1 - area) / (a1 - a0), 0.0, 1.0))
            lin = lin + t * t * (lmax - 1.0)  # montée douce au-dessus du genou, blanc source -> lmax

        lin = lin * self._vignette(h, w)
        lin = cv2.GaussianBlur(lin, (0, 0), max(self._u(self.blur_sigma) * scale, 1e-3))
        if self.rng.random() < self.p_motion_blur:
            lin = cv2.filter2D(lin, -1, self._motion_kernel(), borderType=cv2.BORDER_REFLECT)

        tone_args = (self._u(self.gamma), self._u(self.contrast_s), self._u(self.black_level), self._u(self.white_level))
        white = tone_args[3]
        gain = self._ae_gain(lin, tone_args)
        if self.max_midtone_clip < 1.0 and midtone.mean() > 0.05 and self.p_ae_outlier < 1.0:
            q = float(np.quantile(lin[midtone], 1.0 - self.max_midtone_clip))
            if q > 0:
                gain = min(gain, 1.0 / q)
        lin = lin * gain

        if self.rng.random() < self.p_bloom:
            over = np.clip(lin - 1.0, 0, None)
            if over.max() > 0:
                lin = lin + self._u(self.bloom_strength) * cv2.GaussianBlur(over, (0, 0), self._u(self.bloom_sigma) * scale)

        y = self._tone(lin, *tone_args)
        sig = np.clip(lin, 0, 1)
        rn, sn = self._u(self.read_noise_dn), self._u(self.shot_noise_dn_at_white)
        if rn > 0 or sn > 0:
            y = y + self.rng.standard_normal(y.shape).astype(np.float32) * np.sqrt(rn ** 2 + sn ** 2 * sig)
        if self.rng.random() < self.p_row_noise:
            y = y + self.rng.normal(0, self.row_noise_dn, (h, 1)).astype(np.float32)
        y = np.where(sig >= 1.0, white, np.minimum(y, white))
        out = np.clip(np.rint(y), 0, 255).astype(np.uint8)

        if self.rng.random() < self.p_jpeg:
            q = int(self.rng.integers(self.jpeg_quality[0], self.jpeg_quality[1] + 1))
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return out


# ----------------------------------------------------------------------------- intégration PyTorch
import torch  # noqa: E402


def _to_numpy_uint8(img) -> np.ndarray:
    """PIL / ndarray HWC / tensor CHW (uint8 ou float [0,1]) -> ndarray uint8 HW ou HWC."""
    if isinstance(img, torch.Tensor):
        t = img.detach().cpu()
        if t.is_floating_point():
            t = (t.clamp(0, 1) * 255).round()
        a = t.to(torch.uint8).numpy()
        return a[0] if a.shape[0] == 1 else np.transpose(a, (1, 2, 0))
    return np.asarray(img)


class CameraTransform:
    """Transform torchvision « classique » (classification) : image -> tensor float (C, H, W).

    train=True  : simulateur complet aléatoire
    train=False : partie fixe uniquement (déterministe)
    out_channels: 1 (recommandé pour le NPU) ou 3 (gris répliqué pour un backbone RGB)
    normalize   : (x - CAM_MEAN) / CAM_STD avec les stats de la vraie caméra
    """

    def __init__(self, train: bool = True, out_channels: int = 1, normalize: bool = True,
                 out_size: tuple[int, int] | None = (CAM_W, CAM_H), **sim_kw):
        self.sim = CameraSim(out_size=out_size, **sim_kw) if train else CameraSim.fixed(out_size=out_size, **sim_kw)
        self.out_channels = out_channels
        self.normalize = normalize

    def to_tensor(self, a: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(a).float().div_(255.0)[None]
        if self.normalize:
            t = (t - CAM_MEAN) / CAM_STD
        if self.out_channels == 3:
            t = t.expand(3, -1, -1).contiguous()
        return t

    def __call__(self, img) -> torch.Tensor:
        return self.to_tensor(self.sim(_to_numpy_uint8(img)))

    def __repr__(self):
        return f"{type(self).__name__}(train={self.sim.p_jpeg > 0}, out_channels={self.out_channels})"


try:
    from torchvision import tv_tensors
    from torchvision.transforms import v2 as T

    class CameraSimV2(T.Transform):
        """Transform torchvision v2 : modifie seulement les images ; boîtes, masques, labels passent
        tels quels (le simulateur est photométrique). À placer APRÈS les transforms géométriques
        et le Resize en 120x160."""

        def __init__(self, train: bool = True, out_channels: int = 1, **sim_kw):
            super().__init__()
            sim_kw.setdefault("out_size", None)  # la taille est gérée par T.Resize (pour que les boîtes suivent)
            self.sim = CameraSim(**sim_kw) if train else CameraSim.fixed(**sim_kw)
            self.out_channels = out_channels

        def _apply(self, inpt):
            from PIL import Image
            # seules les images sont modifiées ; boîtes, masques, labels, etc. passent tels quels
            if isinstance(inpt, tv_tensors.TVTensor) and not isinstance(inpt, tv_tensors.Image):
                return inpt
            if not isinstance(inpt, (torch.Tensor, Image.Image, np.ndarray)) or (
                    isinstance(inpt, torch.Tensor) and inpt.ndim not in (2, 3)):
                return inpt
            a = self.sim(_to_numpy_uint8(inpt))
            t = torch.from_numpy(a)[None]
            if self.out_channels == 3:
                t = t.expand(3, -1, -1).contiguous()
            return tv_tensors.Image(t)

        # torchvision >= 0.21 appelle `transform`, les versions précédentes `_transform`
        def transform(self, inpt, params):
            return self._apply(inpt)

        def _transform(self, inpt, params):
            return self._apply(inpt)

    _HAS_V2 = True
except Exception:  # pragma: no cover
    _HAS_V2 = False


def build_transforms(train: bool = True, task: str = "classification", out_channels: int = 1,
                     normalize: bool = True, geometric: bool = True, **sim_kw):
    """Pipeline complet prêt à l'emploi.

    task="classification" : retourne un callable image -> tensor (C,120,160).
    task="detection" / "segmentation" : pipeline torchvision v2, appel tf(img, target) ;
        boîtes (tv_tensors.BoundingBoxes) et masques (tv_tensors.Mask) suivent les transforms géométriques.

    Ordre : géométrie (crop/flip) -> resize 160x120 -> simulateur caméra -> tensor normalisé.
    Le simulateur est en DERNIER : vignettage et flou sont liés au repère du capteur.
    """
    if not _HAS_V2:
        if task != "classification":
            raise RuntimeError("torchvision >= 0.16 requis pour detection/segmentation")
        return CameraTransform(train=train, out_channels=out_channels, normalize=normalize, **sim_kw)

    ops = [T.ToImage()]
    if train and geometric:
        if task == "classification":
            ops += [T.RandomResizedCrop((CAM_H, CAM_W), scale=(0.6, 1.0), ratio=(4 / 3 * 0.85, 4 / 3 / 0.85), antialias=True),
                    T.RandomHorizontalFlip()]
        else:
            ops += [T.RandomZoomOut(fill=0, side_range=(1.0, 1.5), p=0.3),
                    T.RandomIoUCrop() if task == "detection" else T.RandomResizedCrop((CAM_H * 2, CAM_W * 2), scale=(0.5, 1.0), antialias=True),
                    T.RandomHorizontalFlip()]
    ops += [T.Resize((CAM_H, CAM_W), antialias=True)]
    if task == "detection":
        ops += [T.ClampBoundingBoxes(), T.SanitizeBoundingBoxes(min_size=2)]
    ops += [CameraSimV2(train=train, out_channels=out_channels, **sim_kw), T.ToDtype(torch.float32, scale=True)]
    if normalize:
        ops += [T.Normalize([CAM_MEAN] * out_channels, [CAM_STD] * out_channels)]
    return T.Compose(ops)


# ----------------------------------------------------------------------------- aperçu en ligne de commande
if __name__ == "__main__":
    import argparse
    import glob

    p = argparse.ArgumentParser(description="Aperçu des augmentations caméra sur des images du dataset")
    p.add_argument("dossier", help="dossier d'images (recherche récursive)")
    p.add_argument("--n", type=int, default=8, help="nombre d'images")
    p.add_argument("--variantes", type=int, default=3, help="tirages aléatoires par image")
    p.add_argument("--out", default="apercu_augmentation.png")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    files = sorted(f for f in glob.glob(os.path.join(a.dossier, "**", "*"), recursive=True) if f.lower().endswith(exts))
    if not files:
        raise SystemExit(f"aucune image trouvée dans {a.dossier}")
    rng = np.random.default_rng(a.seed)
    files = [files[i] for i in rng.choice(len(files), min(a.n, len(files)), replace=False)]

    sim, fixed = CameraSim(seed=a.seed), CameraSim.fixed()
    rows = []
    for f in files:
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is None:
            continue
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        src = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
        rows.append(np.hstack([src, fixed(im)] + [sim(im) for _ in range(a.variantes)]))
    grid = cv2.resize(np.vstack(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(a.out, grid)
    print(f"{a.out} : colonnes = source | partie fixe (val) | {a.variantes} tirages train")
