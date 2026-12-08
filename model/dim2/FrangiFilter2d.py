#https://github.com/isyiming/Frangi-filter-based-Hessian
# Implement the above function in torch-gpu

# It will instead process a video instead of a frame such that resource can be reused 
# The purpose of this is to accelerate
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from functools import partial

def create_layer(Sigma, device):
    S_round = torch.round(3*Sigma)
    grid_range = torch.arange(-S_round, S_round+1, 1)
    [X,Y] = torch.meshgrid(grid_range,grid_range)

    DGaussxx = 1/(2*math.pi*pow(Sigma,4)) * (X**2/pow(Sigma,2) - 1) * torch.exp(-(X**2 + Y**2)/(2*pow(Sigma,2)))
    DGaussxy = 1/(2*math.pi*pow(Sigma,6)) * (X*Y) * torch.exp(-(X**2 + Y**2)/(2*pow(Sigma,2)))   
    DGaussyy = 1/(2*math.pi*pow(Sigma,4)) * (Y**2/pow(Sigma,2) - 1) * torch.exp(-(X**2 + Y**2)/(2*pow(Sigma,2)))
    Dlayer = torch.nn.Conv2d(1, 3, grid_range.shape[0], padding='same', bias = False, device = device)
    Dlayer.weight.data[0,0,:,:] = DGaussxx
    Dlayer.weight.data[1,0,:,:] = DGaussxy
    Dlayer.weight.data[2,0,:,:] = DGaussyy

    return Dlayer

def Hessian2D(Dlayer, frames, device):
    # Input : frames [B,1,H,W] grey scale image, dlayer conv layers built with sigma
    # Output: The 2d Hessian of the image
    with torch.no_grad():
        frames = frames.to(device)
        out = Dlayer(frames)

    return out[:,None,0,:,:], out[:,None,1,:,:], out[:,None,2,:,:]


def eig2image(Dxx,Dxy,Dyy):
    # This function eig2image calculates the eigen values from the
    # hessian matrix, sorted by abs value. And gives the direction
    # of the ridge (eigenvector smallest eigenvalue) .
    # input:Dxx,Dxy,Dyy图像的二阶导数
    # output:Lambda1,Lambda2,Ix,Iy
    #Compute the eigenvectors of J, v1 and v2


    tmp = torch.sqrt( (Dxx - Dyy)**2 + 4*Dxy**2)

    v2x = 2*Dxy
    v2y = Dyy - Dxx + tmp

    mag = torch.sqrt(v2x**2 + v2y**2)
    i = torch.Tensor(mag!=0)

    v2x[i==True] = v2x[i==True]/mag[i==True]
    v2y[i==True] = v2y[i==True]/mag[i==True]

    v1x = -v2y 
    v1y = v2x

    mu1 = 0.5*(Dxx + Dyy + tmp)
    mu2 = 0.5*(Dxx + Dyy - tmp)

    check=abs(mu1)>abs(mu2)
            
    Lambda1=mu1.clone().detach()
    Lambda1[check==True] = mu2[check==True]
    Lambda2=mu2.clone().detach()
    Lambda2[check==True] = mu1[check==True]
    
    Ix=v1x
    Ix[check==True] = v2x[check==True]
    Iy=v1y
    Iy[check==True] = v2y[check==True]
    
    return Lambda1,Lambda2,Ix,Iy

def FrangiFilter2D(I, device):
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    I = I.type(torch.float32)

    # defaultoptions = {'FrangiScaleRange':(1,10), 'FrangiScaleRatio':2, 'FrangiBetaOne':0.5, 'FrangiBetaTwo':15,'BlackWhite':True};  
    defaultoptions = {'FrangiScaleRange':(1,10), 'FrangiScaleRatio':1, 'FrangiBetaOne':1, 'FrangiBetaTwo':10,'BlackWhite':True};  
    options=defaultoptions

    sigmas=torch.arange(options['FrangiScaleRange'][0],options['FrangiScaleRange'][1],options['FrangiScaleRatio'])
    sigmas.sort()#升序

    beta  = torch.tensor(2*pow(options['FrangiBetaOne'],2),device=device)
    c     = torch.tensor(2*pow(options['FrangiBetaTwo'],2),device=device)

    #存储滤波后的图像
    shape=(I.shape[0],len(sigmas),I.shape[2],I.shape[3])
    ALLfiltered=torch.zeros(shape, device=device) 

    #Frangi filter for all sigmas 
    Rb=0
    S2=0

    
    Dlayers = [create_layer(sigma, device) for sigma in sigmas]

    for i in range(len(sigmas)):

        #Make 2D hessian
        [Dxx,Dxy,Dyy] = Hessian2D(Dlayers[i],I,device)

        #Correct for scale 
        Dxx = pow(sigmas[i],2)*Dxx  
        Dxy = pow(sigmas[i],2)*Dxy  
        Dyy = pow(sigmas[i],2)*Dyy
         
        #Calculate (abs sorted) eigenvalues and vectors  
        [Lambda2,Lambda1,Ix,Iy]=eig2image(Dxx,Dxy,Dyy)  


        #Compute some similarity measures  
        Lambda1[Lambda1==0] = torch.finfo(torch.float64).eps

        Rb = (Lambda2/Lambda1)**2  
        S2 = Lambda1**2 + Lambda2**2
        
        #Compute the output image
        Ifiltered = torch.exp(-Rb/ beta) * (torch.ones(I.shape, device=device)-torch.exp(-S2/c))

        #see pp. 45  
        if(options['BlackWhite']): 
            Ifiltered[Lambda1<0]=0
        else:
            Ifiltered[Lambda1>0]=0
        
        #store the results in 3D matrices  
        ALLfiltered[:,i,:,:] = Ifiltered[:,0,:,:]
        #ALLangles[:,:,i] = angles

        # Return for every pixel the value of the scale(sigma) with the maximum   
        # output pixel value  
    if len(sigmas) > 1:
        maxout , _ = torch.max(ALLfiltered, dim = 1)
    maxout = maxout[:,None,:,:]
    return maxout


class FrangiFilter2d(nn.Module):
    def __init__(self):
        super(FrangiFilter2d, self).__init__()
        self.frangi_filter = FrangiFilter2D

    def forward(self, x):
        # x: (B, 1, H, W) grayscale image
        input = x*255
        if input.shape[1] != 1:
            input = x[:,0,:,:].unsqueeze(1)
        x = self.frangi_filter(input, input.device)
        # x = x.repeat(1, 3, 1, 1)
        return x


class FrangiFilter2dLearnable(nn.Module):
    """DFM (Differentiable Frangi Module): same vesselness response as
    FrangiFilter2d, but the K scales are learnable.

    The fixed version builds one Conv2d per sigma (kernels differ in *size*,
    which blocks gradients to sigma).  Here the support is fixed to
    ceil(3*max_sigma) and each derivative kernel is a 1-D Gaussian-derivative
    pair, constructed from the current sigma on every forward pass, so sigma
    receives gradients.  beta=2, c=200 and the Lambda1<0 suppression match the
    fixed implementation, so a fixed-sigma control is obtained by freezing
    ``sigmas`` (requires_grad=False).
    """

    def __init__(self, sigmas=(1.0, 3.0, 5.0, 7.0, 9.0), learnable=True,
                 beta1=1.0, beta2=10.0, min_sigma=0.5):
        super().__init__()
        sig = torch.as_tensor(sigmas, dtype=torch.float32)
        self.min_sigma = min_sigma
        # inverse softplus so that softplus(raw)+min == init
        raw = torch.log(torch.expm1((sig - min_sigma).clamp(min=1e-3)))
        if learnable:
            self.raw_sigmas = nn.Parameter(raw)
        else:
            self.register_buffer('raw_sigmas', raw)
        self.beta = 2.0 * beta1 ** 2
        self.c = 2.0 * beta2 ** 2
        self.out_channels = 1

    @property
    def sigmas(self):
        return F.softplus(self.raw_sigmas) + self.min_sigma

    def _kernels(self, s):
        """1-D Gaussian-derivative kernels for one sigma.  The support is
        ceil(3*sigma), exactly as in create_layer(), so a frozen instance
        reproduces FrangiFilter2d bit-for-bit (no extra DC from a longer
        support)."""
        R = int(torch.ceil(3.0 * s).item())
        x = torch.arange(-R, R + 1, dtype=s.dtype, device=s.device)
        g0 = torch.exp(-x ** 2 / (2 * s ** 2))
        g0 = g0 / g0.sum()
        g1 = -x / s ** 2 * g0
        g2 = (x ** 2 - s ** 2) / s ** 4 * g0
        return g0, g1, g2, R

    def _response(self, I, i):
        """Vesselness at scale index ``i`` for an already scaled image I."""
        s = self.sigmas[i]
        g0, g1, g2, R = self._kernels(s)
        L = g0.numel()
        w0x = g0.view(1, 1, 1, L)
        w0y = g0.view(1, 1, L, 1)
        w1x = g1.view(1, 1, 1, L)
        w1y = g1.view(1, 1, L, 1)
        w2x = g2.view(1, 1, 1, L)
        w2y = g2.view(1, 1, L, 1)
        Dxx = F.conv2d(F.conv2d(I, w2x, padding=(0, R)), w0y, padding=(R, 0))
        Dyy = F.conv2d(F.conv2d(I, w0x, padding=(0, R)), w2y, padding=(R, 0))
        Dxy = F.conv2d(F.conv2d(I, w1x, padding=(0, R)), w1y, padding=(R, 0))

        s2 = self.sigmas[i] ** 2
        Dxx, Dxy, Dyy = s2 * Dxx, s2 * Dxy, s2 * Dyy

        # clamp keeps d(sqrt)/dq finite where the discriminant is ~0
        # (otherwise the gradient is 0/0 = NaN and leaks into sigma)
        tmp = torch.sqrt(((Dxx - Dyy) ** 2 + 4 * Dxy ** 2).clamp_min(1e-12))
        mu1 = 0.5 * (Dxx + Dyy + tmp)
        mu2 = 0.5 * (Dxx + Dyy - tmp)
        swap = mu1.abs() > mu2.abs()
        lam_small = torch.where(swap, mu2, mu1)   # |lambda1| <= |lambda2|
        lam_large = torch.where(swap, mu1, mu2)

        # same convention as the fixed filter: R_B = (lambda_small/lambda_large)^2,
        # dark ridges (lambda_large > 0) only.  Matches FrangiFilter2D, whose
        # eig2image returns (Lambda1, Lambda2) assigned in the opposite order.
        denom = torch.where(lam_large.abs() < 1e-12,
                            torch.full_like(lam_large, 1e-12), lam_large)
        Rb = (lam_small / denom) ** 2
        S2 = lam_small ** 2 + lam_large ** 2
        V = torch.exp(-Rb / self.beta) * (1.0 - torch.exp(-S2 / self.c))
        return torch.where(lam_large < 0, torch.zeros_like(V), V)

    def scale_responses(self, x):
        """Per-scale vesselness [B,K,H,W] (E2 scale-radius response matrix)."""
        if x.shape[1] != 1:
            x = x[:, 0:1]
        I = (x * 255.0).float()
        return torch.stack([self._response(I, i)[:, 0]
                            for i in range(self.sigmas.shape[0])], dim=1)

    def forward(self, x):
        if x.shape[1] != 1:
            x = x[:, 0:1]
        I = (x * 255.0).float()
        best = None
        for i in range(self.sigmas.shape[0]):
            V = self._response(I, i)
            best = V if best is None else torch.maximum(best, V)
        return best