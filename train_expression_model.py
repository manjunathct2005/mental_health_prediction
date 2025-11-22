# train_expression_model.py
import os, random, pickle, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

# USER CONFIG - adjust paths before running
CSV_LABELS = r"D:/images/train_labels.csv"
OUTPUT_DIR = r"./models"
IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 3
N_FOLDS = 1
SEED = 42
BACKBONE = "MobileNetV2"

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

df = pd.read_csv(CSV_LABELS)
df['filepath'] = df['filepath'].astype(str)
le = LabelEncoder(); df['label_idx'] = le.fit_transform(df['label'])
num_classes = len(le.classes_)
print('Classes:', list(le.classes_))

AUTOTUNE = tf.data.AUTOTUNE
def make_ds(df_sub, batch=BATCH_SIZE, shuffle=False, is_train=False):
    paths = df_sub['filepath'].values.tolist()
    labels = df_sub['label_idx'].values.tolist()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(2048, seed=SEED)
    def _parse(p, l):
        b = tf.io.read_file(p)
        img = tf.image.decode_image(b, channels=3, expand_animations=False)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        if is_train:
            img = tf.image.random_flip_left_right(img)
        return img, tf.one_hot(l, num_classes)
    ds = ds.map(_parse, num_parallel_calls=AUTOTUNE).batch(batch).prefetch(AUTOTUNE)
    return ds

def build_model():
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    if BACKBONE == 'MobileNetV2':
        base = tf.keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_tensor=inp, pooling='avg')
    else:
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet', input_tensor=inp, pooling='avg')
    x = base.output
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    model = models.Model(inputs=inp, outputs=out)
    return model, base

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
X = df['filepath'].values; y = df['label_idx'].values
oof = np.zeros((len(df), num_classes), dtype=np.float32)
for fold, (tr_idx, va_idx) in enumerate(skf.split(X,y), 1):
    print('Fold', fold)
    df_tr = df.iloc[tr_idx].reset_index(drop=True)
    df_va = df.iloc[va_idx].reset_index(drop=True)
    tr_ds = make_ds(df_tr, batch=BATCH_SIZE, shuffle=True, is_train=True)
    va_ds = make_ds(df_va, batch=BATCH_SIZE, shuffle=False, is_train=False)
    model, base = build_model()
    base.trainable = False
    model.compile(optimizer=optimizers.Adam(1e-3), loss=tf.keras.losses.CategoricalCrossentropy(), metrics=['accuracy'])
    ckpt = os.path.join(OUTPUT_DIR, f'fold{fold}_best.h5')
    cbs = [callbacks.ModelCheckpoint(ckpt, monitor='val_accuracy', save_best_only=True, save_weights_only=True)]
    model.fit(tr_ds, validation_data=va_ds, epochs=1, callbacks=cbs)
    base.trainable = True
    model.compile(optimizer=optimizers.Adam(1e-4), loss=tf.keras.losses.CategoricalCrossentropy(), metrics=['accuracy'])
    model.fit(tr_ds, validation_data=va_ds, epochs=EPOCHS, callbacks=cbs)
    if os.path.exists(ckpt):
        try: model.load_weights(ckpt); print('Loaded best weights')
        except: pass
    model.save(os.path.join(OUTPUT_DIR, f'saved_fold_{fold}'))
    preds = model.predict(va_ds)
    oof[va_idx] = preds
from sklearn.metrics import classification_report
y_true = df['label_idx'].values; y_pred = np.argmax(oof, axis=1)
print(classification_report(y_true, y_pred, target_names=list(le.classes_)))
with open(os.path.join(OUTPUT_DIR, 'label_encoder.pkl'),'wb') as f:
    pickle.dump(le, f)
print('Done. Models saved in', OUTPUT_DIR)
