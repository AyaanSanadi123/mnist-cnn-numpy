import numpy as np


class Conv3X3:
    def __init__(self, in_channels, num_filters):
        self.in_channels = in_channels
        self.num_filters = num_filters

        # He initialization for ReLU activations: shape (num_filters, 3, 3, in_channels)
        scale = np.sqrt(2 / (3 * 3 * in_channels))
        self.filters = np.random.randn(num_filters, 3, 3, in_channels) * scale
        self.biases = np.zeros(num_filters)

    def forward(self, input):
        # input shape: (h, w, in_channels)
        self.last_input = input
        h, w, _ = input.shape
        out_h, out_w = h - 2, w - 2
        output = np.zeros((out_h, out_w, self.num_filters))

        for i in range(3):
            for j in range(3):
                patch = input[i:i + out_h, j:j + out_w, :]
                output += np.tensordot(patch, self.filters[:, i, j, :], axes=([2], [1]))

        return output + self.biases

    def backprop(self, d_L_d_out, learn_rate):
        out_h, out_w, _ = d_L_d_out.shape
        d_L_d_filters = np.zeros_like(self.filters)
        d_L_d_input = np.zeros_like(self.last_input)

        for i in range(3):
            for j in range(3):
                patch = self.last_input[i:i + out_h, j:j + out_w, :]
                d_L_d_filters[:, i, j, :] = np.tensordot(d_L_d_out, patch, axes=([0, 1], [0, 1]))
                d_L_d_input[i:i + out_h, j:j + out_w, :] += np.tensordot(
                    d_L_d_out, self.filters[:, i, j, :], axes=([2], [0])
                )

        d_L_d_biases = np.sum(d_L_d_out, axis=(0, 1))

        # SGD update
        self.filters -= learn_rate * d_L_d_filters
        self.biases -= learn_rate * d_L_d_biases

        return d_L_d_input
