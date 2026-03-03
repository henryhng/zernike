
import numpy as np
from math import factorial

def noll_to_nm(j):
    if j < 1:
        raise ValueError("Noll indices start at 1")
    n = 0
    j1 = j - 1
    while j1 >= n + 1:
        n += 1
        j1 -= n
    m = (-n + 2 * j1)
    return n, m

def zernike_radial(n, m, r):
    m = abs(m)
    R = np.zeros_like(r)
    for k in range((n - m)//2 + 1):
        c = ((-1)**k * factorial(n - k) /
             (factorial(k) *
              factorial((n + m)//2 - k) *
              factorial((n - m)//2 - k)))
        R += c * r**(n - 2*k)
    return R

def zernike(n, m, r, theta):
    mask = r <= 1.0
    Z = np.zeros_like(r)
    R = zernike_radial(n, m, r)
    if m > 0:
        N = np.sqrt(2*(n+1))
        Z = N * R * np.cos(m*theta)
    elif m < 0:
        N = np.sqrt(2*(n+1))
        Z = N * R * np.sin(-m*theta)
    else:
        N = np.sqrt(n+1)
        Z = N * R
    Z = Z * mask
    return Z

def zernike_from_noll(j, r, theta):
    n, m = noll_to_nm(j)
    return zernike(n, m, r, theta)

def make_pupil_grid(N=512):
    y, x = np.indices((N, N), dtype=float)
    x = (x - (N-1)/2) / ((N-1)/2)
    y = (y - (N-1)/2) / ((N-1)/2)
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    aperture = (r <= 1.0).astype(float)
    return x, y, r, theta, aperture

def psf_from_wavefront(W, aperture_mask, oversample=2):
    k = 2*np.pi
    P = aperture_mask * np.exp(1j * k * W)
    N = P.shape[0]
    pad = int((oversample-1)*N/2)
    Ppad = np.pad(P, ((pad,pad),(pad,pad)), mode='constant')
    Ef = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(Ppad)))
    PSF = np.abs(Ef)**2
    PSF /= PSF.max() if PSF.max()!=0 else 1.0
    OTF = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(PSF)))
    OTF /= OTF[OTF.shape[0]//2, OTF.shape[1]//2].real if OTF.size>0 else 1.0
    return PSF, OTF

def mtf_from_otf(OTF):
    return np.abs(OTF) / np.max(np.abs(OTF))

def wavefront_from_coeffs(coeffs, r, theta):
    W = np.zeros_like(r, dtype=float)
    for j, amp in coeffs.items():
        W += amp * zernike_from_noll(j, r, theta)
    return W
