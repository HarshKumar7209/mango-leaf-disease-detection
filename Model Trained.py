import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# Dataset path — FIX 1: use forward slashes or raw string to avoid escape issues
data_dir = "D:\Leaf Disease ML\Leaf d"

# FIX 2: added augmentation to reduce overfitting on training data
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2,
    shear_range=0.1
)

# Validation should only rescale — no augmentation
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train = train_datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

val = val_datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='validation'
)

# Print class mapping so you can verify order matches app.py
print("Class indices:", train.class_indices)

# FIX 3: added Dropout layers to prevent overfitting
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),   # extra conv block for better features
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),                             # FIX 3: dropout to reduce overfitting
    layers.Dense(8, activation='softmax')            # 8 classes
])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# FIX 4: increased epochs; added callbacks for early stopping & saving best model
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("model.h5", save_best_only=True, verbose=1)
]

# Train
model.fit(
    train,
    validation_data=val,
    epochs=20,          # FIX 4: more epochs (EarlyStopping will stop when val loss plateaus)
    callbacks=callbacks
)

print("Model saved as model.h5")
print("Class mapping:", train.class_indices)
