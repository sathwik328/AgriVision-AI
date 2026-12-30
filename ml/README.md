# Leaf model

MobileNetV3-Small with the last three blocks fine-tuned. Weights start from the MIT-licensed
PyTorch release at https://github.com/d-li14/mobilenetv3.pytorch (ImageNet).

## Data (download into one folder, called DATA below)

| Folder | Source | Licence |
|---|---|---|
| `plantvillage/` | github.com/spMohanty/PlantVillage-Dataset (with its `leaf-map.json`) | CC BY-SA 3.0, cite Mohanty et al. 2016 |
| `plantdoc/` | github.com/pratikkayal/PlantDoc-Dataset | CC BY 4.0, cite Singh et al. 2020 |
| `rice_a/` | github.com/aldrin233/RiceDiseases-DataSet | no licence file: replace before any commercial use |
| `rice_b_x/` | github.com/jonathanrjpereira/Rice-Disease-Classification (unzipped) | GPL-3.0 |
| `inet/` | github.com/EliSchwartz/imagenet-sample-images (only as "not a leaf") | ImageNet terms |
| `mnv3/repo/` | github.com/d-li14/mobilenetv3.pytorch | MIT |

## Rebuild

    pip install torch numpy pillow scipy
    python3 -I prepare.py DATA CACHE      # splits that keep photos of one leaf together
    python3 -I train.py  DATA CACHE       # about 20 minutes on two CPU cores; resumes if stopped
    python3 -I export.py DATA CACHE ..    # int8 weights, honest test scores, sample photos
    node ../tests/parity.mjs DATA/parity  # the browser engine must match PyTorch

`export.py` writes `src/assets/model.bin`, `model.json` (with the test scores shown in the app)
and the sample photos, all from the test split.
