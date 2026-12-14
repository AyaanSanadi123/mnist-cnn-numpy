import numpy as np 

class MaxPool2:
    # 2*2 grid 

    def iterate_regions(self,image):
        # image -> (26,26,8)
        h, w, _ = image.shape

        new_h = h // 2
        new_w = w // 2

        for i in range(new_h):
            for j in range(new_w):
                im_region = image[(i * 2):(i * 2 + 2), (j * 2):(j * 2 + 2)]
                yield im_region, i, j
                # this gives you the grid where max pooling must be done 


    def forward(self,input):
        # input is the conv.forward -> (26,26,8)
        self.last_input = input 
        h,w,num_filters = input.shape 

        # output will be 13*13*8 vector 
        output = np.zeros((h//2,w//2,num_filters))

        for im_region, i, j in self.iterate_regions(input):
            for f in range(num_filters):
                output[i,j,f] = np.amax(im_region[:,:,f])

        return output 

    def backprop(self, d_L_d_out, learn_rate=None):
        #  d_L_d_out is what softmax.back() sends 
        # its shape is 13*13*8, basically what maxpool.forward sent 

        d_L_d_in = np.zeros(self.last_input.shape) # create a 26,26,8 3D array 
        # the derivative of max pooling is 1 for the greatest element and 0 for the others, 
        # the goal is to find the max element in the grid and assign it to the d_L_d_in

        for im_region, i, j in self.iterate_regions(self.last_input):
            # im_region is 2,2,8
            h,w,f = im_region.shape

            for i2 in range(h):
                for j2 in range(w):
                    for f2 in range(f):
                        amax = np.amax(im_region[:,:,f2])

                        if(im_region[i2,j2,f2] == amax):
                            d_L_d_in[i * 2 + i2, j * 2 + j2, f2] = d_L_d_out[i,j,f2] # assign the softmax graidents to the winning postion 

        return d_L_d_in