
class Flatten:

    def forward(self,input):
        self.last_input_shape = input.shape 
        return input.flatten()

    def backprop(self,d_L_d_out,lr):
        return d_L_d_out.reshape(self.last_input_shape)

