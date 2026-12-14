import numpy as np 

class relu:
    def forward(self,input):
        self.last_input = input 
        return np.maximum(0,input)

    def backprop(self, d_L_d_out, learn_rate=None):
        return d_L_d_out*(self.last_input > 0)