import numpy as np
import mnist
mnist.datasets_url = 'https://storage.googleapis.com/cvdf-datasets/mnist/'


from conv import Conv3X3
from relu import relu
from maxpool import MaxPool2
from flatten import Flatten
from dense import Dense
from softmax import SoftMax

train_images = mnist.train_images()[:1000]
train_labels = mnist.train_labels()[:1000]
test_images = mnist.test_images()[:1000]
test_labels = mnist.test_labels()[:1000]


layers = [
    # --- Block 1: Input Conv Block ---
    Conv3X3(1,8),                                         # (28, 28, 1)  -> (26, 26, 8)
    relu(),                                             # (26, 26, 8)  -> (26, 26, 8)
    MaxPool2(),                                         # (26, 26, 8)  -> (13, 13, 8)

    # --- Block 2: Hidden Conv Block 1 ---
    Conv3X3(8,16),                                      # (13, 13, 8)  -> (11, 11, 16)
    relu(),                                             # (11, 11, 16) -> (11, 11, 16)
    MaxPool2(),                                         # (11, 11, 16) -> (5, 5, 16)

    # --- Block 3: Hidden Conv Block 2 ---
    Conv3X3(16,32),                                     # (5, 5, 16)   -> (3, 3, 32)
    relu(),                                             # (3, 3, 32)   -> (3, 3, 32)

    # --- Block 4: Output / Classification Head ---
    Flatten(),                                          # (3, 3, 32)   -> (288,)
    Dense(3 * 3 * 32, 64, init='he'),                   # (288,)       -> (64,)
    relu(),                                             # (64,)        -> (64,)
    Dense(64, 10, init='xavier'),                       # (64,)        -> (10,) raw logits
    SoftMax(),                                          # (10,)        -> (10,) probs
]


def forward(image, label):
    # Data preprocessing: [0, 255] -> [-0.5, 0.5] and (28, 28) -> (28, 28, 1)
    out = (image / 255.0) - 0.5
    out = out[:, :, np.newaxis]

    # Forward pass through all 4 blocks
    for layer in layers:
        out = layer.forward(out)

    # Cross-entropy loss (clipped to avoid log(0)) and binary accuracy
    prob_true = np.clip(out[label], 1e-12, 1.0)
    loss = -np.log(prob_true)
    acc = 1 if np.argmax(out) == label else 0

    return out, loss, acc


def train(img, label, lr=0.005):
    # Forward pass
    out, loss, acc = forward(img, label)

    # Initial gradient of Cross-Entropy w.r.t. Softmax output
    gradient = np.zeros(10)
    gradient[label] = -1.0 / np.clip(out[label], 1e-12, 1.0)

    # Backprop in exact reverse order: Block 4 -> Block 3 -> Block 2 -> Block 1
    for layer in reversed(layers):
        gradient = layer.backprop(gradient, lr)

    return loss, acc


def train_loop(epochs, lr=0.005):
    global train_images, train_labels

    for epoch in range(epochs):
        print(f'--- Epoch {epoch + 1} ---')

        # Shuffle dataset at the start of every epoch
        permutation = np.random.permutation(len(train_images))
        train_images = train_images[permutation]
        train_labels = train_labels[permutation]

        loss = 0.0
        num_correct = 0

        for i, (im, label) in enumerate(zip(train_images, train_labels)):
            l, acc = train(im, label, lr=lr)
            loss += l
            num_correct += acc

            if (i + 1) % 100 == 0:
                print(
                    f'[Step {i + 1}] Past 100 steps: '
                    f'Average Loss {loss / 100:.3f} | Accuracy: {num_correct}%'
                )
                loss = 0.0
                num_correct = 0


def test_loop():
    print('\n--- Testing the CNN ---')
    loss = 0.0
    num_correct = 0

    for im, label in zip(test_images, test_labels):
        _, l, acc = forward(im, label)
        loss += l
        num_correct += acc

    num_tests = len(test_images)
    print('Test Loss:', loss / num_tests)
    print('Test Accuracy:', num_correct / num_tests)


if __name__ == '__main__':
    print('4-Block MNIST CNN initialized!')
    train_loop(epochs=3, lr=0.005)
    test_loop()