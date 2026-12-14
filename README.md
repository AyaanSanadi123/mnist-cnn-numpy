# MNIST CNN from Scratch (NumPy)

A Convolutional Neural Network built from scratch using only NumPy (`Conv3X3`, `ReLU`, `MaxPool2`, `Flatten`, `Dense`, `SoftMax`) and trained on MNIST with SGD.

## Experiment Results

Trained on **1,000 MNIST training images** and evaluated on **1,000 MNIST test images** for **3 epochs** (`lr = 0.005`, unpadded 3×3 convolutions).

| Metric | 3-Block CNN | 4-Block CNN (with Block 3 `MaxPool2`) | 4-Block CNN (no Block 3 `MaxPool2`) |
| :--- | :---: | :---: | :---: |
| Conv Architecture | `Conv(1→8) → Pool → Conv(8→16) → Pool` | `+ Conv(16→32) → Pool` | `+ Conv(16→32)` |
| Pre-Flatten Shape | `(5, 5, 16)` → `400` | `(1, 1, 32)` → `32` | `(3, 3, 32)` → `288` |
| Epoch 1 (last 100 steps) | Loss `0.701` \| Acc `79%` | Loss `0.801` \| Acc `73%` | Loss `0.472` \| Acc `84%` |
| Epoch 2 (peak 100 steps) | Loss `0.346` \| Acc `91%` | Loss `0.484` \| Acc `84%` | Loss `0.280` \| Acc `95%` |
| Epoch 3 (peak 100 steps) | Loss `0.220` \| Acc `93%` | Loss `0.348` \| Acc `91%` | Loss `0.103` \| Acc `98%` |
| **Test Loss** | `0.467` | `0.595` | **`0.460`** |
| **Test Accuracy** | **`86.0%`** | `79.4%` | `84.7%` |
| Runtime | 36s | 37s | 37s |

## Key Observations

- **3-Block Baseline (`86.0%` test accuracy):** Best generalization on the 1,000-image subset.
- **4-Block with Block 3 `MaxPool2` (`79.4%` test accuracy):** Without padding, `Conv3X3(16, 32)` outputs `(3, 3, 32)`. Applying `MaxPool2` (`3 // 2 = 1`) drops the bottom row and right column and collapses the spatial map to `(1, 1, 32)` (only 32 features), hurting accuracy.
- **4-Block without Block 3 `MaxPool2` (`84.7%` test accuracy, `0.460` test loss):** Keeping the `(3, 3, 32)` feature map recovered accuracy, achieved the lowest test loss, and converged fastest (up to `98%` training accuracy in Epoch 3), showing mild overfitting on 1,000 samples.
