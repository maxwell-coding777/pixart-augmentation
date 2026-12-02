# Augmentation « caméra QQVGA »

Transforme les images du dataset en images proches de ce que produit la caméra de la board :
160x120, monochrome, pleine plage 0–255. Calibré sur 7 vidéos d'étalonnage (4378 frames).

### Résultat sur des images du dataset

Colonnes : image source | partie fixe (validation) | deux tirages d'entraînement.

![Avant / après augmentation](docs/avant_apres.png)

### Frames réelles de la caméra (référence)

![Frames de la caméra QQVGA](docs/camera_reelle.png)

Dépendances : `numpy`, `opencv-python`, `torch`, `torchvision` (>= 0.16 pour détection/segmentation).
`validate.py` demande aussi `ffmpeg` (et `scikit-image` s'il n'a pas de dossier d'images).

## Utilisation dans PyTorch

```python
from augmentation import build_transforms
train_tf = build_transforms(train=True)                     # classification -> tensor (1,120,160) normalisé
val_tf   = build_transforms(train=False)                    # partie fixe seule, déterministe
det_tf   = build_transforms(train=True, task="detection")   # v2 : img, target -> boîtes ajustées
seg_tf   = build_transforms(train=True, task="segmentation")
```
- `out_channels=3` : gris répliqué si le backbone attend du RGB.
- Les paramètres du simulateur passent en mots-clés, ex. `build_transforms(train=True, p_jpeg=0)`
  si le NPU reçoit les frames brutes du capteur (pas de compression).
- Simulateur seul (numpy uint8 -> uint8 120x160) : `CameraSim()(img)` ; partie fixe : `CameraSim.fixed()(img)`.
- Sûr avec `DataLoader(num_workers>0)` : tirages différents par worker et par epoch.

Aperçu : `python augmentation.py dossier_images --n 8 --out apercu.png`
Validation : `python validate.py <dossier_mp4> [dossier_images_dataset]` → stats réel vs augmenté + `comparaison.png`.

## Modèle d'exposition

L'auto-exposition vise la consigne mesurée sur les frames réelles **sans** source lumineuse (moyenne ≈ 94).
Seuls les pixels déjà quasi blancs dans la source (fenêtres, lampes) sont étendus et saturent, et
seulement s'ils couvrent moins de 30 % de l'image (au-delà c'est une surface claire, pas une lumière).
Les zones saturées comptent à moitié dans la mesure de l'AE, qui assombrit donc un peu le reste,
comme la caméra. Une image sans zone brûlée ne sature pas.

## Ce qui a été mesuré → paramètre

| Mesure | Valeur | Paramètre |
|---|---|---|
| Capteur | monochrome (U=V=128) | conversion en gris |
| Plage | pleine plage, saturation nette à 255 (les MP4 sont en 16–235 : décoder en `-pix_fmt gray`) | `white_level` |
| Niveau de noir (p0.5/frame) | médiane 10 (p5 6, p95 34) | `black_level` 4–16 |
| Consigne d'AE (frames sans lumière directe) | médiane 94 (p10 85, p90 104) | `_AE_SETPOINT_BANK` |
| Pixels saturés | ~0 % sans lumière directe ; 8 % en médiane avec fenêtres/lampes | `highlight_*`, `ae_highlight_weight` |
| Flou (ESF, 70k arêtes) | gaussienne σ≈1.0 px, aucun sharpening | `blur_sigma` 0.8–1.5 |
| Vignettage | coin ≈0.64 (0.5–0.9 selon la vidéo), centre ~4 px plus bas | `vignette_corner` 0.5–0.85 |
| Bruit | ~0.6–1.4 DN (minorant : le H.264 l'a lissé) | `read_noise_dn`, `shot_noise_dn_at_white` |
| Artefacts de blocs | très faibles (ratio 1.02) | `p_jpeg`, `jpeg_quality` 40–85 |
| Normalisation d'entrée | moyenne 99.2/255, écart-type 71.6/255 | `CAM_MEAN`, `CAM_STD` |

Détail complet des mesures : `calibration.json`.
