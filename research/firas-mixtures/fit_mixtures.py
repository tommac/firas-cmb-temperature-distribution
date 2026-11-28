"""Frequency-space tests of mixed blackbodies in the released FIRAS monopole.

Run python3 -B fit_mixtures.py with NumPy and SciPy. Inputs are local except for
the tabulated correlation sequence transcribed below from Fixsen et al. (1996).
Temperatures are observed-frame temperatures. All intensities use kJy/sr.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
DATA = HERE / 'firas_monopole_spec_v1.txt'
DIGEST = 'df793c3dca09ebfa7dbc5aa0ec1951daa8884431bc30eff28a710d7516cf50fa'
TREF = 2.725
# Fixsen et al., Sec. 3.3. Bins are consecutive with spacing 0.4538 cm^-1.
CORRELATION = [1,.176,-.203,.145,.077,-.005,-.022,.032,.053,.025,-.003,.007,
               .029,.029,.003,-.002,.016,.020,.011,.002,.007,.011,.009,.003,
               -.004,-.001,.003,.003,-.001,-.003,.000,.003,.009,.015,.008,.003,
               -.002,.000,-.006,-.006,.000,.002,.008]

def planck(frequency, temperature):
    return 1e23*(2*h*frequency**3/c**2)/np.expm1(h*frequency/(k*temperature))

class Spectrum:
    def __init__(self, foreground_tilt=False, signed_y=False, diagonal=False):
        if sha256(DATA.read_bytes()).hexdigest() != DIGEST:
            raise ValueError('The input differs from the identified NASA spectrum.')
        wave, _, residual, error, galaxy = np.loadtxt(DATA).T
        assert len(wave) == len(CORRELATION) and np.allclose(np.diff(wave),.4538,atol=.01)
        correlation = np.eye(len(wave)) if diagonal else toeplitz(CORRELATION)
        self.chol = cholesky(correlation*np.outer(error,error),lower=True)
        self.freq = wave*100*c
        self.bb = planck(self.freq,TREF)
        self.residual = self.whiten(residual)
        self.x = h*self.freq/(k*TREF)
        self.temp_shape = self.bb*self.x/(-np.expm1(-self.x))  # T dB/dT
        self.y_shape = self.temp_shape*(self.x/np.tanh(self.x/2)-4)
        columns=[galaxy]
        if foreground_tilt:
            columns.append(galaxy*np.log(wave/10))
        if signed_y:
            columns.append(self.y_shape)
        # QR eliminates the unconstrained linear foreground amplitudes in whitened space.
        self.q,_ = np.linalg.qr(self.whiten(np.column_stack(columns)))

    def whiten(self, values):
        return solve_triangular(self.chol,values,lower=True)

    def project(self, values):
        return values-self.q@(self.q.T@values)

    def score(self, temp, fraction, contrast):
        model = ((1-fraction)*(planck(self.freq,temp)-self.bb)
                 +fraction*(planck(self.freq,temp*(1+contrast))-self.bb))
        diff = self.project(self.residual-self.whiten(model))
        return float(diff@diff)

    def profile(self, fraction, contrast):
        # The optimum is near the mean-temperature-preserving starting value.
        center = TREF/(1+fraction*contrast)
        fit = minimize_scalar(lambda t:self.score(t,fraction,contrast),
                              bounds=(center-.04,center+.04),method='bounded',
                              options={'xatol':1e-13})
        assert fit.success and abs(fit.x-center)<.039
        return fit.fun

    def check_y(self):
        columns=self.project(self.whiten(np.column_stack([self.temp_shape,self.y_shape])))
        rhs=self.project(self.residual)
        params,_,_,_ = np.linalg.lstsq(columns,rhs,rcond=None)
        err = np.sqrt(np.diag(np.linalg.inv(columns.T@columns)))
        print(f'Small-distortion fit y = {params[1]*1e6:.3f} ± {err[1]*1e6:.3f} ppm (table covariance only)')

def mixture_test(spec, contrast):
    grid=np.unique(np.r_[0,np.geomspace(1e-7,.5,65),np.linspace(0,.5,101)])
    scores=np.array([spec.profile(f,contrast) for f in grid])
    idx=int(np.argmin(scores))
    lo,hi=grid[max(0,idx-1)],grid[min(len(grid)-1,idx+1)]
    opt=minimize_scalar(lambda f:spec.profile(f,contrast),bounds=(lo,hi),method='bounded',
                        options={'xatol':1e-12})
    best,chi=min([(grid[idx],scores[idx]),(opt.x,opt.fun)],key=lambda p:p[1])
    target=chi+2.71
    # Identify every allowed interval on the subdominant branch; do not assume monotonicity.
    edges=[]
    for x1,x2,v1,v2 in zip(grid[:-1],grid[1:],scores[:-1],scores[1:]):
        if (v1-target)*(v2-target)<0:
            edges.append(brentq(lambda f:spec.profile(f,contrast)-target,x1,x2))
    endpoints=[0,*edges,.5]
    intervals=[]
    for left,right in zip(endpoints[:-1],endpoints[1:]):
        if spec.profile((left+right)/2,contrast)<=target:
            intervals.append(f'[{left:.7f}, {right:.7f}]')
    delta1=spec.profile(.01,contrast)-chi
    print(f'contrast={contrast:.2g}, best f={best:.7f}, chi2={chi:.5f}, '
          f'f at delta<=2.71: {" or ".join(intervals)}, delta(1% weight)={delta1:.5f}')

def main():
    base=Spectrum()
    base.check_y()
    for label,model in [('published galaxy shape',base),('additional Galactic tilt',Spectrum(foreground_tilt=True)),
                        ('signed y nuisance',Spectrum(signed_y=True))]:
        print(label)
        for contrast in [.10,.01]:
            mixture_test(model,contrast)
    print('diagonal covariance sensitivity')
    mixture_test(Spectrum(diagonal=True),.10)

if __name__=='__main__':
    main()
