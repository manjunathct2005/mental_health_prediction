# create_labels_and_splits_updated.py
import os
from pathlib import Path
import pandas as pd
from glob import glob
from sklearn.model_selection import train_test_split

ROOT = r"D:/images"
OUT_DIR = ROOT
PROCESS_SEPARATELY = True
TRAIN_DIR = r"D:/images/train"
VAL_DIR = r"D:/images/validation"
TEST_DIR = ""

EXTS = (".jpg", ".jpeg", ".png", ".bmp")

def normalize_path(p):
    return os.path.normpath(p.replace('/', os.sep))

def scan_existing_split(folder):
    rows = []
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        return rows
    for label in sorted(os.listdir(folder)):
        labdir = os.path.join(folder, label)
        if not os.path.isdir(labdir):
            continue
        for f in glob(os.path.join(labdir, "*")):
            if os.path.splitext(f)[1].lower() in EXTS:
                rows.append((normalize_path(f), label.lower()))
    return rows

def save_csv(rows, outpath):
    import pandas as pd
    df = pd.DataFrame(rows, columns=["filepath","label"]) 
    df.to_csv(outpath, index=False)
    print(f"Wrote {len(df)} rows to {outpath}")
    return df

def main():
    if PROCESS_SEPARATELY:
        train_rows = scan_existing_split(TRAIN_DIR)
        val_rows = scan_existing_split(VAL_DIR)
        save_csv(train_rows, os.path.join(OUT_DIR, 'train_labels.csv'))
        save_csv(val_rows, os.path.join(OUT_DIR, 'val_labels.csv'))
        print('CSV creation done.')
    else:
        print('PROCESS_SEPARATELY is False; implement scan logic.')

if __name__ == '__main__':
    main()
