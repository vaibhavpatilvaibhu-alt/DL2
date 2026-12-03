"""Train the CNN. Outputs models/crack_cnn.keras. Model has Rescaling INSIDE, so feed raw 0-255 pixels."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
IMG, BATCH, EPOCHS = (224, 224), 32, 15
CLASSES = ["no_crack", "crack"]   # index 1 = crack -> sigmoid output = P(crack)

def load(split, shuffle):
    return keras.utils.image_dataset_from_directory(
        f"dataset/split/{split}", class_names=CLASSES, label_mode="binary",
        image_size=IMG, batch_size=BATCH, shuffle=shuffle, seed=42)

def build():
    aug = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"),
                            layers.RandomRotation(0.1), layers.RandomZoom(0.1),
                            layers.RandomContrast(0.1)], name="augmentation")
    inp = keras.Input((*IMG, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    x = aug(x)                                    # active only during training
    for f in (32, 64, 128, 128):
        x = layers.Conv2D(f, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="crackvision_cnn")

if __name__ == "__main__":
    train, val = load("train", True), load("val", False)
    ds = lambda d: d.prefetch(tf.data.AUTOTUNE)
    m = build()
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")])
    m.summary()
    cb = [keras.callbacks.ModelCheckpoint("models/crack_cnn.keras", monitor="val_loss", save_best_only=True),
          keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)]
    m.fit(ds(train), validation_data=ds(val), epochs=EPOCHS, callbacks=cb)
    print("Training finished. Best model saved to models/crack_cnn.keras")
