"""Train both models on a shared manifest. Run: python train.py --data-dir data"""
import argparse
import json
import os
from pathlib import Path
import time
import shutil
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from data_utils import CLASSES, IMAGE_SIZE, find_dataset, scan_dataset, make_split, read_image


def build_model(tf, name, seed):
    K = tf.keras
    inp = K.Input(shape=(*IMAGE_SIZE, 3), name='image_rgb_0_255')
    aug = K.Sequential([K.layers.RandomFlip('horizontal', seed=seed),
                        K.layers.RandomRotation(0.07, seed=seed+1),
                        K.layers.RandomZoom(0.1, seed=seed+2)], name='train_augmentation')
    x = aug(inp)
    if name == 'cnn':
        x = K.layers.Rescaling(1/255.0)(x)
        for i, filters in enumerate([32,64,128,256]):
            x = K.layers.Conv2D(filters, 3, padding='same', use_bias=False, name=f'conv_{i+1}')(x)
            x = K.layers.BatchNormalization()(x)
            x = K.layers.Activation('relu')(x)
            if i < 3:
                x = K.layers.MaxPooling2D()(x)
        x = K.layers.Activation('linear', name='cam_features')(x)
    elif name == 'mobilenetv2':
        x = K.layers.Rescaling(1/127.5, offset=-1)(x)
        backbone = K.applications.MobileNetV2(input_shape=(*IMAGE_SIZE,3), include_top=False, weights='imagenet')
        backbone.trainable = False
        x = backbone(x, training=False)
        x = K.layers.Activation('linear', name='cam_features')(x)
    else:
        raise ValueError(name)
    x = K.layers.GlobalAveragePooling2D()(x)
    x = K.layers.Dropout(0.25, seed=seed)(x)
    logits = K.layers.Dense(len(CLASSES), name='logits')(x)
    out = K.layers.Activation('softmax', name='probabilities')(logits)
    model = K.Model(inp, out, name=name)
    model.compile(optimizer=K.optimizers.Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def build_dataset(tf, subset, root, batch, train, seed):
    paths = [str(root / p) for p in subset.path]
    ds = tf.data.Dataset.from_tensor_slices((paths, subset.class_id.astype('int32').to_numpy()))
    if train:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    def decode(p, y):
        def get_image(v):
            return read_image(v.decode('utf-8'))
        image = tf.numpy_function(get_image, [p], tf.float32)
        image.set_shape((*IMAGE_SIZE, 3))
        return image, y
    options = tf.data.Options()
    options.experimental_deterministic = True
    return ds.with_options(options).map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output', default='artifacts')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-images', type=int, default=5000, help='Minimum citra valid; modul membolehkan 3000 hanya sebagai pengecualian.')
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.min_images < 1:
        parser.error('epochs, batch-size, dan min-images wajib positif')
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError: pass
    root = find_dataset(args.data_dir)
    print(f'Dataset: {root}; validating images...')
    df, summary = scan_dataset(root)
    if len(df) < args.min_images:
        raise ValueError(f'Hanya {len(df)} gambar valid; minimal {args.min_images}.')
    manifest = make_split(df, args.seed)
    parts = {s: manifest[manifest.split == s].reset_index(drop=True) for s in ['train','validation','test']}
    summary.update({'dataset_source':'https://www.kaggle.com/datasets/alessiocorrado99/animals10',
                    'seed': args.seed, 'image_size': list(IMAGE_SIZE), 'split_counts': {s: len(v) for s,v in parts.items()},
                    'class_names': CLASSES, 'epochs_max':args.epochs, 'batch_size':args.batch_size,
                    'split_ratios':[0.70,0.15,0.15], 'tensorflow_version':tf.__version__})
    print(json.dumps(summary, indent=2))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # All output is written to a staging folder first: failed runs do not overwrite completed experiment.
    with tempfile.TemporaryDirectory(prefix='faunalens_', dir=output.parent) as temporary:
        stage = Path(temporary)
        manifest.to_csv(stage/'split_manifest.csv', index=False)
        (stage/'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        rows = []
        y_true = parts['test'].class_id.to_numpy()
        for name, display in [('cnn','CNN'),('mobilenetv2','MobileNetV2')]:
            print(f'\n=== Training {display} ===')
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(args.seed)
            train_ds = build_dataset(tf, parts['train'], root, args.batch_size, True, args.seed)
            val_ds = build_dataset(tf, parts['validation'], root, args.batch_size, False, args.seed)
            test_ds = build_dataset(tf, parts['test'], root, args.batch_size, False, args.seed)
            model = build_model(tf, name, args.seed)
            model.summary()
            callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
                         tf.keras.callbacks.ModelCheckpoint(str(stage/f'{name}.keras'), monitor='val_loss', save_best_only=True),
                         tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=2, factor=0.5, min_lr=1e-6)]
            start = time.perf_counter()
            hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=1)
            duration = time.perf_counter()-start
            pd.DataFrame(hist.history).assign(epoch=np.arange(1,len(hist.history['loss'])+1)).to_csv(stage/f'{name}_history.csv',index=False)
            # Saved checkpoint is the best validation-loss model, not the final epoch.
            model = tf.keras.models.load_model(stage/f'{name}.keras', compile=False)
            probs = model.predict(test_ds, verbose=1)
            yp = probs.argmax(axis=1)
            labels = list(range(len(CLASSES)))
            report = classification_report(y_true, yp, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0)
            pd.DataFrame(report).T.to_csv(stage/f'{name}_report.csv')
            pd.DataFrame(confusion_matrix(y_true,yp,labels=labels),index=CLASSES,columns=CLASSES).to_csv(stage/f'{name}_confusion.csv')
            pd.DataFrame({'path':parts['test'].path,'actual':[CLASSES[i] for i in y_true], 'predicted':[CLASSES[i] for i in yp], 'confidence':probs.max(axis=1)}).to_csv(stage/f'{name}_predictions.csv',index=False)
            rows.append({'model':display, 'key':name,'accuracy':accuracy_score(y_true,yp),
                         'precision_macro':precision_score(y_true,yp,average='macro',zero_division=0),
                         'recall_macro':recall_score(y_true,yp,average='macro',zero_division=0),
                         'f1_macro':f1_score(y_true,yp,average='macro',zero_division=0),
                         'f1_weighted':f1_score(y_true,yp,average='weighted',zero_division=0),
                         'training_seconds':duration, 'epochs_run':len(hist.history['loss']),
                         'best_epoch':int(np.argmin(hist.history['val_loss'])+1),
                         'parameters':int(model.count_params()),
                         'model_size_mb':(stage/f'{name}.keras').stat().st_size/1e6,'test_images':len(y_true)})
        pd.DataFrame(rows).to_csv(stage/'comparison.csv', index=False)
        # Comparison CSV copied last, so app never sees a complete new result before its files.
        output.mkdir(parents=True, exist_ok=True)
        for p in sorted(stage.iterdir(), key=lambda p:p.name=='comparison.csv'):
            shutil.copy2(p, output/p.name)
    print('\nCompleted. Test metrics:')
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Artifacts saved: {output}')


if __name__ == '__main__':
    main()
