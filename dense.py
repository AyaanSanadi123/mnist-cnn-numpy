import numpy as np 

class Dense:
    def __init__(self,input_len,nodes,init='he'):
        # nodes is the output len eg ->(64 -> 10)
        if init == 'he':
            scale = np.sqrt(2 / input_len)
        elif init == 'xavier':
            scale = np.sqrt(1 / input_len)
        else:
            raise ValueError(f"Unknown init: {init}")

        self.weights = np.random.randn(input_len, nodes) * scale
        self.biases = np.zeros(nodes) 

    def forward(self,input):
        self.last_input = input # useful for backprop 

        # A = x * W + b
        return np.dot(input,self.weights) + self.biases

    def backprop(self ,d_L_d_out, learn_rate):

        # graident wrt weight 
        d_L_d_w = np.outer(self.last_input, d_L_d_out) # 2D array of shape (input,nodes)

        # graident of biases which is just d_L_d_out
        d_L_d_b = d_L_d_out

        # graident of input
        d_L_d_input = np.dot(self.weights, d_L_d_out) # shape is input len 

        # SGD, 
        self.weights -= learn_rate * d_L_d_w
        self.biases -= learn_rate * d_L_d_b

        return d_L_d_input