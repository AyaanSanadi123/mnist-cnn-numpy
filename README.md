# MNIST CNN from Scratch (NumPy)

A minimal CNN implemented from scratch using only NumPy (`Conv3X3`, `ReLU`, `MaxPool2`, `Flatten`, `Dense`, `SoftMax`) and trained on MNIST with SGD.

## Results

1,000 train / 1,000 test images · 3 epochs · `lr = 0.005` · unpadded 3×3 convs

| Model | Flatten Size | Test Loss | Test Accuracy |
| :--- | :---: | :---: | :---: |
| 3-Block CNN | 400 | 0.467 | **86.0%** |
| 4-Block (with 3rd Pool) | 32 | 0.595 | 79.4% |
| 4-Block (no 3rd Pool) | 288 | **0.460** | 84.7% |

- Pooling the 3×3 map in the 4-block model shrinks it to 1×1 (32 features), dropping accuracy to 79.4%.
- Removing that 3rd pool restores performance (lowest test loss at 0.460), though it slightly overfits the 1,000-sample subset compared to the 3-block baseline.
