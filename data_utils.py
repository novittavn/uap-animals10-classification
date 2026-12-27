"""Dataset inspection, exact deduplication and deterministic stratified splitting."""
from pathlib import Path
from collections import Counter
import hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

CLASSES = ['butterfly','cat','chicken','cow','dog','elephant','horse','sheep','spider','squirrel']
INDONESIAN = dict(zip(CLASSES, ['Kupu-kupu','Kucing','Ayam','Sapi','Anjing','Gajah','Kuda','Domba','Laba-laba','Tupai']))
ALIASES = dict(zip(['farfalla','gatto','gallina','mucca','cane','elefante','cavallo','pecora','ragno','scoiattolo'], CLASSES))
ALIASES.update({name: name for name in CLASSES})
EXTENSIONS = {'.jpg','.jpeg','.png','.bmp','.webp','.gif','.tif','.tiff'}
IMAGE_SIZE = (224, 224)


def find_dataset(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'Folder dataset tidak ditemukan: {path}')
    for candidate in [path, *sorted(p for p in path.rglob('*') if p.is_dir())]:
        labels = {ALIASES[p.name.lower()] for p in candidate.iterdir() if p.is_dir() and p.name.lower() in ALIASES}
        if labels == set(CLASSES):
            return candidate
    raise ValueError('Tidak ditemukan folder yang berisi seluruh 10 kelas Animals-10 (misalnya raw-img).')


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize(IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)


def scan_dataset(root):
    root = Path(root)
    by_hash, conflicts = {}, set()
    invalid, duplicate, total = 0, 0, 0
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.lower() not in ALIASES:
            continue
        label = ALIASES[folder.name.lower()]
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
                continue
            total += 1
            try:
                with Image.open(p) as image:
                    image.verify()
                # Decode pixels as well: verify() alone may miss truncated images.
                with Image.open(p) as image:
                    image.load()
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
            except (OSError, ValueError, Image.DecompressionBombError):
                invalid += 1
                continue
            if digest in by_hash:
                duplicate += 1
                if by_hash[digest]['label'] != label:
                    conflicts.add(digest)
                continue
            by_hash[digest] = {'path': p.relative_to(root).as_posix(), 'label': label, 'class_id': CLASSES.index(label), 'sha256': digest}
    records = [v for h,v in by_hash.items() if h not in conflicts]
    if not records:
        raise ValueError('Tidak ada citra valid.')
    df = pd.DataFrame(records)
    missing = set(CLASSES) - set(df.label)
    if missing:
        raise ValueError(f'Kelas kosong setelah validasi: {sorted(missing)}')
    summary = {'files_found': total, 'invalid_images': invalid, 'duplicate_files': duplicate,
               'conflicting_unique_images_removed': len(conflicts), 'usable_images': len(df),
               'class_counts': {c: int((df.label == c).sum()) for c in CLASSES}}
    return df, summary


def make_split(df, seed=42):
    train, other = train_test_split(df, test_size=0.30, stratify=df.class_id, random_state=seed)
    val, test = train_test_split(other, test_size=0.50, stratify=other.class_id, random_state=seed)
    out = pd.concat([train.assign(split='train'),val.assign(split='validation'),test.assign(split='test')], ignore_index=True)
    assert out.sha256.is_unique
    for name in ['train','validation','test']:
        assert set(out.loc[out.split == name, 'label']) == set(CLASSES), f'Kelas tidak lengkap di {name}'
    return out
