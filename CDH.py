# this is the core code of CDH module
import torch
import numpy as np
from numpy import linalg as LA
from config import args

def CDH(image1, image2):
    """ Perform SVD on each channel of two images, swap their V matrices, and return new image """
    image1 = image1.float()
    image2 = image2.float()
    
    new_image1 = torch.zeros_like(image1)

    if args.dataset == 'fundus':
        for i in range(3):

            alpha = np.random.rand()
            # print('alpha:', alpha)

            U1, S1, V1T = LA.svd(image1[:, :, i], full_matrices=False)
            U2, S2, V2T = LA.svd(image2[:, :, i], full_matrices=False)

            S1_new = alpha * S1 + (1 - alpha) * S2
            S2_new = alpha * S2 + (1 - alpha) * S1

            new_image1[:, :, i] = (U1 @ torch.diag(S1_new) @ V1T)
    else:
        alpha = np.random.rand()
        # print('alpha:', alpha)

        U1, S1, V1T = LA.svd(image1, full_matrices=False)
        U2, S2, V2T = LA.svd(image2, full_matrices=False)

        if len(S2) < len(S1):
            S2 = torch.cat((S2, torch.zeros(len(S1) - len(S2)).to(S2.device)))
        elif len(S2) > len(S1):
            S2 = S2[:len(S1)]

        S1_new = alpha * S1 + (1 - alpha) * S2
        S2_new = alpha * S2 + (1 - alpha) * S1

        new_image1 = (U1 @ torch.diag(S1_new) @ V1T)

    new_image1 = new_image1.clamp(0, 255)

    return new_image1.to(torch.uint8)

