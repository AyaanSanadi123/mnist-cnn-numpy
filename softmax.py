import numpy as np 

class SoftMax:
    def forward(self,input):
        shifted = input - np.max(input)
        exp = np.exp(shifted)
        self.last_out = exp / np.sum(exp)
        return self.last_out

    def backprop(self,d_L_d_out, learn_rate=None):
        p = self.last_out
        return p * (d_L_d_out - np.dot(d_L_d_out, p))