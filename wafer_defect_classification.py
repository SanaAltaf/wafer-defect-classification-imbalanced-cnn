 ============================================================================ # WAFER DEFECT CLASSIFICATION - COMPLETE TRAINING (FIXED)
# ============================================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
 from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix from sklearn.utils.class_weight import compute_class_weight
import os
print("="*80)
print("WAFER DEFECT CLASSIFICATION - TRAINING") print("="*80)
os.makedirs('outputs', exist_ok=True)
# ============================================================================ # 1. LOAD DATA
# ============================================================================
print("\n[1/9] Loading data...")
data = np.load('wafer_data_clean.npz') X = data['images']
y = data['labels']
class_names = data['label_names']
print(f"✓ X shape: {X.shape}") print(f"✓ y shape: {y.shape}") print(f"✓ Classes: {len(class_names)}")
# ============================================================================ # 2. REMOVE DONUT CLASS (only 1 sample)
# ============================================================================
print("\n[2/9] Handling class imbalance...")
# Find Donut class index
donut_idx = np.where(class_names == 'Donut')[0][0] print(f" Removing 'Donut' class (only 1 sample)")
# Remove Donut samples
mask = y != donut_idx X = X[mask]
y = y[mask]
 ⚠

 # Update class labels (shift down indices above donut)
y = np.where(y > donut_idx, y - 1, y) # Remove Donut from class names
class_names = np.delete(class_names, donut_idx)
print(f"✓ Remaining: {len(X)} samples, {len(class_names)} classes")
print(f"✓ Classes: {', '.join(class_names)}")
# ============================================================================ # 3. PREPROCESS
# ============================================================================
print("\n[3/9] Preprocessing...")
# Transpose
X = np.transpose(X, (0, 2, 3, 1)) print(f"✓ Reshaped: {X.shape}")
# Normalize
X = X.astype('float32') / 255.0
print(f"✓ Normalized: [{X.min():.2f}, {X.max():.2f}]")
# ============================================================================ # 4. SPLIT DATA
# ============================================================================
print("\n[4/9] Splitting data...")
X_train, X_temp, y_train, y_temp = train_test_split( X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
print(f"✓ Train: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)") print(f"✓ Val: {X_val.shape[0]} ({X_val.shape[0]/len(X)*100:.1f}%)") print(f"✓ Test: {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")
 
 # Class weights
class_weights = compute_class_weight(
'balanced', classes=np.unique(y_train), y=y_train
)
class_weight_dict = dict(enumerate(class_weights)) print(f"✓ Class weights computed")
# ============================================================================ # 5. DATA AUGMENTATION
# ============================================================================
print("\n[5/9] Setting up augmentation...")
data_augmentation = keras.Sequential([ layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.2), layers.RandomZoom(0.1), layers.RandomContrast(0.1),
])
print("✓ Augmentation ready")
# ============================================================================ # 6. BUILD MODEL
# ============================================================================
print("\n[6/9] Building model...")
model = models.Sequential([ layers.Input(shape=(26, 26, 3)), data_augmentation,
# Conv Block 1
layers.Conv2D(32, (3, 3), activation='relu', padding='same'), layers.BatchNormalization(),
layers.Conv2D(32, (3, 3), activation='relu', padding='same'), layers.BatchNormalization(),
layers.MaxPooling2D((2, 2)), layers.Dropout(0.25),
# Conv Block 2
 
 layers.Conv2D(64, (3, 3), activation='relu', padding='same'), layers.BatchNormalization(),
layers.Conv2D(64, (3, 3), activation='relu', padding='same'), layers.BatchNormalization(),
layers.MaxPooling2D((2, 2)), layers.Dropout(0.25),
# Conv Block 3
layers.Conv2D(128, (3, 3), activation='relu', padding='same'), layers.BatchNormalization(),
layers.MaxPooling2D((2, 2)),
layers.Dropout(0.4),
   # Dense layers
layers.Flatten(),
layers.Dense(256, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.5), layers.Dense(128, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.5),
# Output
layers.Dense(len(class_names), activation='softmax') ])
model.compile( optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy']
)
print(f"✓ Model built ({model.count_params():,} parameters)")
# ============================================================================ # 7. TRAIN MODEL
# ============================================================================
print("\n[7/9] Training model...")
print(" This will take 20-30 minutes with GPU...") print("="*80)
 ⏰

  early_stopping = EarlyStopping(
monitor='val_loss', patience=15, restore_best_weights=True, verbose=1
)
reduce_lr = ReduceLROnPlateau(
monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1
)
history = model.fit(
X_train, y_train,
batch_size=32,
epochs=100,
validation_data=(X_val, y_val), class_weight=class_weight_dict, callbacks=[early_stopping, reduce_lr], verbose=1
)
print("\n✓ Training complete!")
# ============================================================================ # 8. EVALUATE
# ============================================================================
print("\n[8/9] Evaluating...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n{'='*80}")
print("TEST RESULTS")
print(f"{'='*80}")
print(f"Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)") print(f"Loss: {test_loss:.4f}")
print(f"{'='*80}") # Predictions
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print("\n" + classification_report(y_test, y_pred, target_names=class_names, digits=4))

  # Per-class accuracy
print("\nPer-Class Accuracy:") print("-" * 40)
for i, name in enumerate(class_names):
mask = y_test == i if mask.sum() > 0:
acc = (y_pred[mask] == y_test[mask]).mean() print(f"{name:12s}: {acc:.4f} ({acc*100:.2f}%)")
# ============================================================================ # 9. VISUALIZATIONS
# ============================================================================
print("\n[9/9] Creating visualizations...") # Training history
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].plot(history.history['accuracy'], label='Train', linewidth=2) axes[0].plot(history.history['val_accuracy'], label='Val', linewidth=2) axes[0].set_xlabel('Epoch', fontsize=12) axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold') axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].plot(history.history['loss'], label='Train', linewidth=2) axes[1].plot(history.history['val_loss'], label='Val', linewidth=2) axes[1].set_xlabel('Epoch', fontsize=12) axes[1].set_ylabel('Loss', fontsize=12)
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold') axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/training_history.png', dpi=300, bbox_inches='tight') print("✓ Saved: outputs/training_history.png")
plt.close()
# Confusion matrix

 cm = confusion_matrix(y_test, y_pred)
 plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
xticklabels=class_names, yticklabels=class_names) plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix', fontsize=14, fontweight='bold') plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight') print("✓ Saved: outputs/confusion_matrix.png")
plt.close()
# Normalized confusion matrix
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(10, 8))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
xticklabels=class_names, yticklabels=class_names) plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold') plt.tight_layout() plt.savefig('outputs/confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
print("✓ Saved: outputs/confusion_matrix_normalized.png")
plt.close()
# Sample predictions
fig, axes = plt.subplots(3, 5, figsize=(15, 10))
axes = axes.ravel()
indices = np.random.choice(len(X_test), 15, replace=False)
for i, idx in enumerate(indices):
axes[i].imshow(X_test[idx])
true_label = class_names[y_test[idx]]
pred_label = class_names[y_pred[idx]]
color = 'green' if y_test[idx] == y_pred[idx] else 'red' axes[i].set_title(f"True: {true_label}\nPred: {pred_label}",
color=color, fontsize=9, fontweight='bold') axes[i].axis('off')

  plt.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/sample_predictions.png', dpi=300, bbox_inches='tight') print("✓ Saved: outputs/sample_predictions.png")
plt.close()
# Class distribution
unique, counts = np.unique(y_test, return_counts=True) plt.figure(figsize=(10, 6))
plt.bar([class_names[i] for i in unique], counts, color='steelblue') plt.xlabel('Class', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Test Set Class Distribution', fontsize=14, fontweight='bold') plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/class_distribution.png', dpi=300, bbox_inches='tight') print("✓ Saved: outputs/class_distribution.png")
plt.close()
# ============================================================================ # 10. SAVE MODEL AND RESULTS
# ============================================================================
print("\n[10/10] Saving model and results...") model.save('outputs/wafer_classifier.h5')
print("✓ Model saved: outputs/wafer_classifier.h5")
# Save results
results = {
'test_accuracy': float(test_acc),
'test_loss': float(test_loss), 'epochs_trained': len(history.history['loss']), 'class_names': class_names.tolist(), 'total_samples': len(X),
'train_samples': len(X_train),
'val_samples': len(X_val),
'test_samples': len(X_test)

}
import json
with open('outputs/results.json', 'w') as f:
json.dump(results, f, indent=2)
print("✓ Results saved: outputs/results.json")
# ============================================================================ # FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print(" TRAINING COMPLETE!")
print("="*80)
print(f"\n Final Results:")
print(f" • Test Accuracy: {test_acc*100:.2f}%")
print(f" • Test Loss: {test_loss:.4f}")
print(f" • Epochs Trained: {len(history.history['loss'])}") print(f" • Total Parameters: {model.count_params():,}") print(f" • Classes: {len(class_names)}")
print(f"\n Generated Files:")
print(f" ✓ outputs/wafer_classifier.h5")
print(f" ✓ outputs/training_history.png")
print(f" ✓ outputs/confusion_matrix.png")
print(f" ✓ outputs/confusion_matrix_normalized.png") print(f" ✓ outputs/sample_predictions.png")
print(f" ✓ outputs/class_distribution.png")
print(f" ✓ outputs/results.json")
print("\n" + "="*80)
print(" ALL DONE! Ready for Phase 2: Report Writing!") print("="*80)

# ============================================================ # FIX: RE-VISUALIZE WITH CORRECT IMAGE SCALING
# ============================================================
import numpy as np
import matplotlib.pyplot as plt
print("="*60)
print("FIXING SAMPLE PREDICTIONS VISUALIZATION") print("="*60)
# Load the ORIGINAL data (before normalization)
data = np.load('wafer_data_clean.npz') X_original = data['images']
y_original = data['labels'] class_names = data['label_names']
# Remove Donut class
donut_idx = np.where(class_names == 'Donut')[0][0]
 mask = y_original != donut_idx
X_original = X_original[mask]
y_original = y_original[mask]
y_original = np.where(y_original > donut_idx, y_original - 1, y_original) class_names = np.delete(class_names, donut_idx)
# Transpose to correct format
X_original = np.transpose(X_original, (0, 2, 3, 1))
print(f"✓ Original data loaded")
print(f" Shape: {X_original.shape}")
print(f" Range: [{X_original.min():.2f}, {X_original.max():.2f}]")
# Check if already normalized
if X_original.max() <= 1.0:
print("✓ Data is already normalized [0, 1]") X_vis = X_original
else:
print("✓ Normalizing data [0, 255] -> [0, 1]") X_vis = X_original.astype('float32') / 255.0
# Split the same way (to match test set)
from sklearn.model_selection import train_test_split
X_train_vis, X_temp_vis, y_train_vis, y_temp_vis = train_test_split( X_vis, y_original, test_size=0.30, random_state=42, stratify=y_original
)
X_val_vis, X_test_vis, y_val_vis, y_test_vis = train_test_split(
X_temp_vis, y_temp_vis, test_size=0.50, random_state=42, stratify=y_temp_vis
)
# Load predictions
import tensorflow as tf
model = tf.keras.models.load_model('outputs/wafer_classifier.h5')
# Make predictions on test set
y_pred = np.argmax(model.predict(X_test_vis, verbose=0), axis=1)
print(f"\n✓ Predictions loaded")
print(f" Test samples: {len(X_test_vis)}")
 
  # Create CORRECTED sample predictions visualization
fig, axes = plt.subplots(3, 5, figsize=(15, 10))
axes = axes.ravel()
indices = np.random.choice(len(X_test_vis), 15, replace=False)
for i, idx in enumerate(indices): # Display image axes[i].imshow(X_test_vis[idx])
true_label = class_names[y_test_vis[idx]] pred_label = class_names[y_pred[idx]]
color = 'green' if y_test_vis[idx] == y_pred[idx] else 'red'
axes[i].set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9, fontweight='bold')
axes[i].axis('off')
plt.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/sample_predictions_FIXED.png', dpi=300, bbox_inches='tight') print("\n✓ Saved: outputs/sample_predictions_FIXED.png")
plt.close()
# Also create a figure showing the actual wafer patterns
fig, axes = plt.subplots(2, 4, figsize=(12, 6)) axes = axes.ravel()
for i, class_idx in enumerate(range(len(class_names))): # Find first sample of this class
sample_idx = np.where(y_test_vis == class_idx)[0]
if len(sample_idx) > 0:
axes[i].imshow(X_test_vis[sample_idx[0]]) axes[i].set_title(class_names[class_idx], fontsize=12, fontweight='bold') axes[i].axis('off')
plt.suptitle('Sample Wafer Images by Class', fontsize=14, fontweight='bold') plt.tight_layout()

plt.savefig('outputs/wafer_samples_by_class.png', dpi=300, bbox_inches='tight') print("✓ Saved: outputs/wafer_samples_by_class.png")
plt.close()
print("\n" + "="*60)
print(" VISUALIZATIONS FIXED!") print("="*60)
print("\nNew files created:")
print(" • sample_predictions_FIXED.png") print(" • wafer_samples_by_class.png") print("\nYou can now display these properly!")