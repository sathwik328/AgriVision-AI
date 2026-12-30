"""Build leak-aware train/val/test splits and cache 256px squares. Run: python3 -I prepare.py DATA CACHE"""
import collections, glob, json, os, random, re, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASSES, SIZE

DATA, CACHE = sys.argv[1], sys.argv[2]
rng = random.Random(7)
items = []

PV = {'Corn_(maize)___healthy': 'maize_healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'maize_gray_leaf_spot',
      'Corn_(maize)___Common_rust_': 'maize_common_rust', 'Corn_(maize)___Northern_Leaf_Blight': 'maize_northern_blight',
      'Tomato___healthy': 'tomato_healthy', 'Tomato___Early_blight': 'tomato_early_blight', 'Tomato___Late_blight': 'tomato_late_blight',
      'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'tomato_leaf_curl', 'Tomato___Bacterial_spot': 'tomato_bacterial_spot',
      'Potato___healthy': 'potato_healthy', 'Potato___Early_blight': 'potato_early_blight', 'Potato___Late_blight': 'potato_late_blight',
      'Pepper,_bell___healthy': 'capsicum_healthy', 'Pepper,_bell___Bacterial_spot': 'capsicum_bacterial_spot'}
CAP = 1000

leafmap = json.load(open(f'{DATA}/plantvillage/leaf-map.json'))
def group_of(folder, name):
    key = name.split('___')[-1].rsplit('.', 1)[0].lower()
    key = re.sub(r'\s*copy(\s*\d+)?', '', key).strip()
    for v in leafmap.get(key, []):
        if v.startswith(folder + ':::'):
            return v
    if folder.startswith('Corn'):
        nums = re.findall(r'\d+', key)
        return f'{folder}:n{int(nums[-1]) // 20 if nums else key}'
    return f'{folder}:{re.sub(r"[.]\d+$", "", key)}'

def split_groups(entries, fractions=(('test', 0.2), ('val', 0.08))):
    groups = collections.defaultdict(list)
    for e in entries:
        groups[e['group']].append(e)
    keys = sorted(groups)
    rng.shuffle(keys)
    total, done, i = len(entries), 0, 0
    for name, frac in fractions:
        got = 0
        while i < len(keys) and got < total * frac:
            for e in groups[keys[i]]:
                e['split'] = name
            got += len(groups[keys[i]])
            i += 1
    for k in keys[i:]:
        for e in groups[k]:
            e['split'] = 'train'

for folder, cls in PV.items():
    names = sorted(os.listdir(f'{DATA}/plantvillage/raw/color/{folder}'))
    masks = {}
    seg = f'{DATA}/plantvillage/raw/segmented/{folder}'
    for m in os.listdir(seg):
        masks[re.sub(r'(_final_masked)?\.jpg$', '', m, flags=re.I)] = f'{seg}/{m}'
    entries = [{'src': 'pv', 'path': f'{DATA}/plantvillage/raw/color/{folder}/{n}', 'cls': cls, 'group': group_of(folder, n),
                'mask': masks.get(n.rsplit('.', 1)[0])} for n in names]
    if len(entries) > CAP:  # sample whole groups so one leaf never straddles the cap
        g = collections.defaultdict(list)
        for e in entries:
            g[e['group']].append(e)
        keys = sorted(g)
        rng.shuffle(keys)
        entries = []
        for k in keys:
            if len(entries) >= CAP:
                break
            entries += g[k]
    split_groups(entries)
    items += entries

# rice: photos on white paper (group by minute taken) and field close-ups (group by runs of 8)
RB = {'Healthy': 'rice_healthy', 'LeafBlast': 'rice_blast', 'BrownSpot': 'rice_brown_spot', 'Hispa': 'rice_hispa'}
for folder, cls in RB.items():
    entries = []
    for p in sorted(glob.glob(f'{DATA}/rice_b_x/Rice_All/{folder}/*')):
        n = os.path.basename(p)
        m = re.search(r'(\d{8}_\d{4})', n)
        entries.append({'src': 'white', 'path': p, 'cls': cls, 'group': f'{cls}:{m.group(1) if m else n}'})
    split_groups(entries)
    items += entries
for folder, cls in {'Bacterial leaf blight/orig': 'rice_bacterial_blight', 'blast/Orig': 'rice_blast', 'brownspot/orig': 'rice_brown_spot'}.items():
    files = sorted(f for f in glob.glob(f'{DATA}/rice_a/{folder}/*') if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    entries = [{'src': 'ricefield', 'path': p, 'cls': cls, 'group': f'{cls}:a{i // 8}'} for i, p in enumerate(files)]
    split_groups(entries)
    items += entries

PD = {'Corn Gray leaf spot': 'maize_gray_leaf_spot', 'Corn leaf blight': 'maize_northern_blight', 'Corn rust leaf': 'maize_common_rust',
      'Tomato leaf': 'tomato_healthy', 'Tomato Early blight leaf': 'tomato_early_blight', 'Tomato leaf late blight': 'tomato_late_blight',
      'Tomato leaf yellow virus': 'tomato_leaf_curl', 'Tomato leaf bacterial spot': 'tomato_bacterial_spot',
      'Potato leaf early blight': 'potato_early_blight', 'Potato leaf late blight': 'potato_late_blight',
      'Bell_pepper leaf': 'capsicum_healthy', 'Bell_pepper leaf spot': 'capsicum_bacterial_spot'}
OTHER = ['Apple Scab Leaf', 'Apple leaf', 'Apple rust leaf', 'Blueberry leaf', 'Cherry leaf', 'Peach leaf', 'Raspberry leaf',
         'Soyabean leaf', 'Squash Powdery mildew leaf', 'Strawberry leaf', 'grape leaf', 'grape leaf black rot']
for folder, cls in list(PD.items()) + [(f, 'other_leaf') for f in OTHER]:
    files = sorted(glob.glob(f'{DATA}/plantdoc/train/{folder}/*') + glob.glob(f'{DATA}/plantdoc/test/{folder}/*'))
    rng.shuffle(files)
    for i, p in enumerate(files):
        u = i / len(files)
        split = ('test' if u < 0.4 else 'val' if u < 0.52 else 'train') if cls != 'other_leaf' else ('test' if u < 0.2 else 'val' if u < 0.28 else 'train')
        items.append({'src': 'field' if cls != 'other_leaf' else 'other', 'path': p, 'cls': cls, 'split': split, 'group': p})

PLANTY = r'corn|ear\b|acorn|hip\b|buckeye|fig\b|pineapple|banana|jackfruit|custard|pomegranate|lemon|orange|strawberry|Granny|cabbage|broccoli|cauliflower|zucchini|cucumber|artichoke|bell_pepper|cardoon|mushroom|daisy|slipper|greenhouse|pot\b|hay\b|rapeseed|squash|agaric|gyromitra|stinkhorn|earthstar|hen-of|bolete|coral_fungus|leaf'
files = sorted(f for f in glob.glob(f'{DATA}/inet/*.JPEG') if not re.search(PLANTY, os.path.basename(f), re.I))
rng.shuffle(files)
for i, p in enumerate(files):
    u = i / len(files)
    items.append({'src': 'thing', 'path': p, 'cls': 'not_a_leaf', 'split': 'test' if u < 0.2 else 'val' if u < 0.28 else 'train', 'group': p})


def load(e):
    im = ImageOps.exif_transpose(Image.open(e['path'])).convert('RGB')
    rgb = np.asarray(ImageOps.fit(im, (SIZE, SIZE), Image.BILINEAR), np.uint8)
    mask = None
    if e['src'] == 'pv' and e.get('mask'):
        seg = np.asarray(ImageOps.fit(Image.open(e['mask']).convert('RGB'), (SIZE, SIZE), Image.BILINEAR), np.int16)
        mask = ndimage.binary_fill_holes(ndimage.binary_opening(seg.sum(2) > 24))
    elif e['src'] == 'white':
        hsv = np.asarray(Image.fromarray(rgb).convert('HSV'), np.int16)
        mask = ndimage.binary_fill_holes(ndimage.binary_opening((hsv[..., 1] > 55) | (hsv[..., 2] < 90)))
        mask = ndimage.binary_dilation(mask)
    if mask is not None and not 0.03 < mask.mean() < 0.97:
        mask = None
    return rgb, None if mask is None else np.packbits(mask)

if __name__ == '__main__':
    with Pool(2) as pool:
        out = pool.map(load, items, chunksize=32)
    n = len(items)
    imgs = np.lib.format.open_memmap(f'{CACHE}/images.npy', 'w+', np.uint8, (n, SIZE, SIZE, 3))
    masks = np.zeros((n, SIZE * SIZE // 8), np.uint8)
    has = np.zeros(n, bool)
    for i, (rgb, m) in enumerate(out):
        imgs[i] = rgb
        if m is not None:
            masks[i], has[i] = m, True
    imgs.flush()
    np.save(f'{CACHE}/masks.npy', masks)
    np.save(f'{CACHE}/hasmask.npy', has)
    json.dump([{k: e[k] for k in ('src', 'cls', 'split', 'group', 'path')} for e in items], open(f'{CACHE}/items.json', 'w'))
    table = collections.Counter((e['cls'], e['split']) for e in items)
    for c in CLASSES:
        print(f'{c:26s}', ' '.join(f"{s}={table[(c, s)]}" for s in ('train', 'val', 'test')))
    print('total', n, 'masked', int(has.sum()))
