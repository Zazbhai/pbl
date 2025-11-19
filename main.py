import numpy as np
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Multiply, Reshape, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from preprocessing import dataset_loader

# -----------------------------
# Load and preprocess dataset
# -----------------------------
X, y, names = dataset_loader(r"C:\Users\zgarm\OneDrive\Desktop\SIH\augmented_cattle")
X = np.array(X, dtype=np.float32) / 255.0  # Normalize images
y = np.array(y)
num_classes = len(names)

# One-hot encode labels
y = to_categorical(y, num_classes=num_classes)

print("Dataset loaded:", X.shape, y.shape)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training set:", X_train.shape, y_train.shape)
print("Validation set:", X_val.shape, y_val.shape)

# -----------------------------
# Attention Block (Squeeze-and-Excitation)
# -----------------------------
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Multiply

def squeeze_excite_block(input_tensor, ratio=16):
    filters = input_tensor.shape[-1]
    se = GlobalAveragePooling2D()(input_tensor)           # Squeeze
    se = Dense(filters // ratio, activation='relu')(se)   # Excitation step 1
    se = Dense(filters, activation='sigmoid')(se)         # Excitation step 2
    se = Reshape((1, 1, filters))(se)
    return Multiply()([input_tensor, se])                 # Scale features

# -----------------------------
# Build Model with Attention
# -----------------------------
input_tensor = Input(shape=(256, 256, 3))

# MobileNet backbone
base_model = MobileNet(weights='imagenet', include_top=False, input_tensor=input_tensor)
base_model.trainable = False  # Freeze base layers for transfer learning

# Get feature maps
x = base_model.output

# Apply attention
x = squeeze_excite_block(x)

# Classification head
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output_tensor = Dense(num_classes, activation='softmax')(x)

# Final model
model = Model(inputs=input_tensor, outputs=output_tensor)

# -----------------------------
# Compile and Train
# -----------------------------
model.summary()
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

epochs = 40
batch_size = 8

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=batch_size
)

# -----------------------------
# Save Model
# -----------------------------
model.save('attention_cnn_model.h5')
print("Model saved as 'attention_cnn_model.h5'")
