import unittest
from pathlib import Path
import tempfile
import sys
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_utils import ALIASES, CLASSES, find_dataset, scan_dataset, make_split, read_image

class DataTest(unittest.TestCase):
    def test_scan_and_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'raw-img';root.mkdir()
            italian=[x for x in ALIASES if x not in CLASSES]
            rng=np.random.default_rng(42)
            for name in italian:
                folder=root/name;folder.mkdir()
                for i in range(20):
                    Image.fromarray(rng.integers(0,256,(12,12,3),dtype=np.uint8)).save(folder/f'{i}.png')
            folder=root/italian[0];(folder/'bad.jpg').write_text('broken')
            (folder/'duplicate.png').write_bytes((folder/'0.png').read_bytes())
            self.assertEqual(find_dataset(temp),root)
            df,summary=scan_dataset(root)
            self.assertEqual(len(df),200);self.assertEqual(summary['duplicate_files'],1);self.assertEqual(summary['invalid_images'],1)
            parts=make_split(df)
            self.assertEqual(parts.split.value_counts().to_dict(),{'train':140,'validation':30,'test':30})
            self.assertTrue(parts.equals(make_split(df)))
            self.assertTrue(parts.sha256.is_unique)
            self.assertEqual(read_image(root/df.path.iloc[0]).shape,(224,224,3))

if __name__=='__main__': unittest.main()
