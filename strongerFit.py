import numpy as np
import math
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from gaussianFit import Gaussian
from numpy.linalg import inv, LinAlgError
from types import SimpleNamespace

"""
User Editable Parameters

See comments for each parameter's function. It is recommended to leave everything
other than the data file name unchanged.
"""
config = SimpleNamespace(
    data      = "data.txt", # File name or path
    loss      = "linear", # Loss function type, should be callable by np.least_squares
    f_scale   = 1.0, # Scale parameter for loss
    tol       = 1e-12, # Convergence Tolerance (smaller = more precision)
    max_nfev  = 500, # Maximum allowed calls to the Jacobian
    nx        = 8000, # Number of x values evaluated in the integral
    xmax      = 250.0, # Maximum x value evaluated (from 0 to xmax)
    quiet     = False # Hide evaluation logs in the console
)

def load_data(path: Path):
    """
    Unpacks the data in an inputted file with columnar values arranged as seen in the readme.

    Inputs:
    > path: filename/path containing data

    Outputs:
    > omega_deg[idx]: omega values, sorted by omega
    > I_exp[idx]: intensity values, sorted by omega
    > sigma[idx]: standard deviations, sorted by omega
    """
    data = np.loadtxt(path, ndmin=2)
    omega_deg = data[:,0].astype(float)
    I_exp = data[:,1].astype(float)
    sigma = np.sqrt(np.maximum(I_exp, 1.0)) # standard deviation is just sqrt(N) (Poisson), capped at 1.0
    idx = np.argsort(omega_deg) # (in case omega values were not sorted)
    return omega_deg[idx], I_exp[idx], sigma[idx]


def estimate_background(I_exp, frac=0.05):
    """
    Estimates the background intensity (I_backgr as seen in the paper) by taking the median of the
    tips of each tail of the dataset (defaults to 5%).

    Inputs: intensity values (pre-sorted by their associated omega values), frac (default 5%)

    Outputs: the median of the eligible intensity values.
    """
    n=len(I_exp)
    k=max(1,int(frac*n))
    idx=np.r_[0:k, n-k:n]
    return np.median(I_exp[idx])

def estimate_fwhm(omega_deg, I_exp, Ibg):
    """
    Estimates the FWHM of the inputted data.

    Inputs:
    > omega_deg: the inputted omega values
    > I_exp: the inputted (experimental) intensity values
    > Ibg: the background intensity, from estimate_background()

    Outputs:
    > Full Width at Half-Maximum (FWHM)
    """
    y = I_exp - Ibg # Remove background
    y[y < 0] = 0 # Clip anything below zero
    peak = y.max()
    half = peak * 0.5 # "Half-Maximum"
    m =  y>=half
    w = omega_deg[m]
    return w[-1] - w[0] # Return the FWHM

def build_x_grid(base_nx, base_xmax):
    """
    Generates an array of x values to evaluate at. Evaluates at a 1/2*Delta offset.

    Inputs:
    > base_nx: number of x values to be evaluated
    > base_xmax: maximum x value
    
    Outputs:
    > array of x values to be evaluated at (x)
    > the delta between x values (dx)
    """
    dx = base_xmax / base_nx
    x = (np.arange(base_nx) + 0.5) * dx
    return x, dx

class DislocationModelBase:
    def __init__(self, omega_deg, I_exp, nx, xmax, w0_base_deg):
        """
        Initialize Parameters.

        Inputs:
        > omega_deg: inputted omega values
        > I_exp: associated intensity values
        > nx: number of x values to be evaluated at in the integral
        > xmax: maximum x value evaluated for the integral
        > w0_base_deg: Bragg angle (peak angle)
        """
        self.omega_deg = omega_deg
        self.I_exp = I_exp
        self.nx = nx
        self.xmax = xmax
        self.x, self.dx = build_x_grid(nx, xmax)
        self.w0_base_deg = w0_base_deg
        self.omega_rad = np.deg2rad(omega_deg)
    
    def _weight(self, A, B):
        """
        Builds the core function from the paper:

        W(x) = exp(-A * x^2 * ln(1 + B/x))

        And evaluates it for all chosen x. All values are also multiplied by the
        computed delta x, 

        Inputs:
        > A: The value of constant A
        > B: The value of constant B

        Outputs:
        > A vector of computed values at the various chosen x points.
        """
        ratio = B / self.x 
        log_term = np.log1p(ratio)
        expo = -A * (self.x**2) * log_term
        expo = np.maximum(expo, -700.0) # prevent underflow errors
        W = np.exp(expo)
        return W * self.dx

    def evaluate_disl(self, logA, logR, TI, Ibg, logScale, d_w0_deg):
        """
        Evaluates the full expression seen in the paper for all intensity values
        given the inputs.

        Logs of certain parameters are being used for more flexible bounding,
        however this may not actually be too important.

        Inputs:
        > logA: log(A), where A is the integral parameter
        > logR: log(B-1), where B is the integral parameter
        > TI: Vertical scaling factor (I_i/pi, in the paper)
        > Ibg: I_backgr, the background offset
        > logScale: log(scale), horizontal scaling factor
        > d_w0_deg: peak center offset, degrees

        Outputs:
        > Intensity profile (Id)
        > Intermediate calculation parameter tuple
        """
        A = math.exp(logA)
        B = 1.0 + math.exp(logR)
        scale = math.exp(logScale)
        w0_deg = self.w0_base_deg + d_w0_deg

        q = scale * (self.omega_rad - math.radians(w0_deg)) # scaling omega

        wdx = self._weight(A, B) # W(x) for all x
        cos_mat = np.cos(np.outer(q, self.x)) # makes a 2D array
        S = cos_mat @ wdx # W(x)cos(qx), for all I(omega)
        Id = TI * S + Ibg # Integral, from the paper
        return Id, (A, B, scale, w0_deg, q, wdx, cos_mat, S)

    def evaluate_with_jacobian_disl(self, logA, logR, TI, Ibg, logScale, d_w0_deg):
        """
        Builds the Jacobian matrix, by differentiating the intensity with respect to
        every changable parameter.

        Inputs:
        > logA: log of A
        > logR: log of B-1
        > TI: vertical scaling factor
        > Ibg: background intensity
        > logScale: log of the horizontal scaling factor
        > d_w0_deg: peak center offset

        Outputs:
        > Integral (Id)
        > Jacobian (J)
        """
        Id, ctx = self.evaluate_disl(logA, logR, TI, Ibg, logScale, d_w0_deg)
        A, B, scale, w0_deg, q, wdx, cos_mat, S = ctx

        ratio = B / self.x
        log_term = np.log1p(ratio)
        W = wdx / self.dx
        dW_dA = - (self.x**2) * log_term * W
        dW_dB = - (A * (self.x**2) / (B + self.x)) * W
        wA = dW_dA * self.dx
        wB = dW_dB * self.dx

        SA = cos_mat @ wA
        SB = cos_mat @ wB

        qx = np.outer(q, self.x)
        sin_mat = np.sin(qx)
        dS_dq = -(sin_mat @ (self.x * wdx))

        dI_dA = TI * SA
        dI_dB = TI * SB 
        dI_dTI = S
        dI_dIbg = np.ones_like(S)
        dI_dq = TI * dS_dq

        dI_dlogA = dI_dA * A
        dI_dlogR = dI_dB * (B - 1.0)
        dI_dlogScale = dI_dq * q
        dq_dw0deg = -scale * math.pi / 180.0
        dI_ddw0 = dI_dq * dq_dw0deg

        # Jacobian columns
        J = np.column_stack([dI_dlogA, dI_dlogR, dI_dTI, dI_dIbg, dI_dlogScale, dI_ddw0])
        return Id, J

def coarse_guess(model, Ibg0, fwhm_deg):
    A_grid = np.geomspace(1e-5, 1e-2, 30)
    B_grid = np.geomspace(1.1, 1000, 30)
    B_start = 1000

    I_exp = model.I_exp
    tail_pts = np.abs(model.omega_deg - model.w0_base_deg) > 1.5 * fwhm_deg
    core_pts = ~tail_pts

    # set B at B_start and estimate TI while changing A to find best starting A
    bestA, best_rss = None, np.inf 
    for A in A_grid:
        Id, _ = model.evaluate_disl(math.log(A), math.log(B_start-1), 1.0, Ibg0, 0.0, 0.0)
        num = np.dot(I_exp[tail_pts] - Ibg0, Id[tail_pts])
        den = np.dot(Id[tail_pts], Id[tail_pts]) + 1e-30 # in case of divzero issue
        TI_opt = num / den # guess TI
        rss = np.sum(((I_exp[tail_pts] - Ibg0) - TI_opt * Id[tail_pts])**2) # residual sum of squares
        if rss < best_rss:
            best_rss = rss
            bestA = A
    A0 = bestA if bestA is not None else A_grid[0]

    # do the same thing, but guessing B using the guess for what A is
    bestB, best_rss = None, np.inf
    for B in B_grid:
        Id, _ = model.evaluate_disl(math.log(A0), math.log(B - 1), 1.0, Ibg0, 0.0, 0.0)
        num = np.dot(I_exp[core_pts] - Ibg0, Id[core_pts])
        den = np.dot(Id[core_pts], Id[core_pts]) + 1e-30
        TI_opt = num / den
        rss = np.sum(((I_exp[core_pts] - Ibg0) - TI_opt * Id[core_pts])**2)
        if rss < best_rss:
            best_rss = rss
            bestB = B
    B0 = bestB if bestB is not None else B_grid[0]

    Id0, _ = model.evaluate_disl(math.log(A0), math.log(B0 - 1), 1.0, Ibg0, 0.0, 0.0)
    num = np.dot(I_exp - Ibg0, Id0)
    den = np.dot(Id0, Id0) + 1e-30
    TI0 = max(num / den, 1e-12)

    if not config.quiet:
        print(f"Coarse guess: A0={A0:.3g} B0={B0:.3g} TI0={TI0:.3g}")
    return A0, B0, TI0

def run_fit(args):
    """
    The full workflow of the program.
    """
    path = Path(args.data)
    omega_deg, I_exp, sigma = load_data(path) # loading data
    w0_base = omega_deg[np.argmax(I_exp)] # estimate central omega from largest intensity value
    Ibg0 = estimate_background(I_exp) # estimate background intensity
    fwhm_deg = estimate_fwhm(omega_deg, I_exp, Ibg0) # estimate FWHM

    if not args.quiet:
        print(f"Loaded {len(I_exp)} points.")
        print(f"ω0~{w0_base:.6g}°  FWHM~{fwhm_deg:.6g}°  Ibg~{Ibg0:.6g}")

    model = DislocationModelBase(omega_deg, I_exp, nx=args.nx, xmax=args.xmax, w0_base_deg=w0_base)
    A0, B0, TI0 = coarse_guess(model, Ibg0, fwhm_deg) # estimates for A, B, TI

    theta0 = [math.log(A0), math.log(B0 - 1), TI0, Ibg0, 0.0, 0.0] # theta: [logA, logR, TI, Ibg, logScale, d_w0]
    dw_bound = max(2*fwhm_deg, (omega_deg[-1] - omega_deg[0]) * 0.1)
    # note: some of these bounds were shifted around to more reasonable values to reduce runtime, change if necessary
    lb = np.array([-20, -10, 0, -np.inf, -5.0, -dw_bound], dtype=float)
    ub = np.array([+10, +10, np.inf,  np.inf,  +5.0,  +dw_bound], dtype=float)

    def fun(theta):
        logA, logR, TI, Ibg, logScale, d_w0_deg = theta
        Id, _ = model.evaluate_disl(logA, logR, TI, Ibg, logScale, d_w0_deg)
        return (Id - I_exp) / sigma

    def jac(theta):
        logA, logR, TI, Ibg, logScale, d_w0_deg = theta
        _, Jd = model.evaluate_with_jacobian_disl(logA, logR, TI, Ibg, logScale, d_w0_deg)
        return Jd / sigma[:, None] 
    
    res = least_squares(fun, theta0, jac=jac, bounds=(lb, ub),
                        method='trf', xtol=args.tol, ftol=args.tol, gtol=args.tol,
                        max_nfev=args.max_nfev, loss=args.loss, f_scale=args.f_scale,
                        verbose=2 if not args.quiet else 0)

    logA, logR, TI, Ibg, logScale, d_w0_deg = res.x
    A_best = math.exp(logA)
    B_best = 1.0 + math.exp(logR)
    scale_best = math.exp(logScale)
    w0_best = w0_base + d_w0_deg

    # Uncertainties/Correlations
    dof = max(1, len(I_exp) - len(res.x))
    chi2 = np.sum(res.fun**2)
    s_sq = chi2 / dof # reduced chi square
    try:
        JTJ = res.jac.T @ res.jac
        cov = inv(JTJ) * s_sq  # covariance
        diag = np.clip(np.diag(cov), 0, np.inf)
        perr = np.sqrt(diag)

        # 1 std. dev. on transformed params
        sig_logA, sig_logR, sig_TI, sig_Ibg, sig_logScale, sig_dw0 = perr
        sig_A = A_best * sig_logA
        sig_B = (B_best - 1.0) * sig_logR
        sig_scale = scale_best * sig_logScale
        sig_w0 = sig_dw0

    except LinAlgError:
        sig_TI = sig_Ibg = sig_A = sig_B = sig_scale = sig_w0 = np.nan

    # Print Parameters
    if not args.quiet:
        print("\n~~~ Best-fit parameters (±1σ) ~~~")
        print(f"A                = {A_best:.6g} ± {sig_A:.2g}")
        print(f"B                = {B_best:.6g} ± {sig_B:.2g}")
        print(f"TI               = {TI:.6g} ± {sig_TI:.2g}")
        print(f"Ibg              = {Ibg:.6g} ± {sig_Ibg:.2g}")
        print(f"scale            = {scale_best:.6g} ± {sig_scale:.2g}")
        print(f"omega0 (deg)     = {w0_best:.6g} ± {sig_w0:.2g}")
        print(f"reduced chi^2    = {s_sq:.3g}") 

    # Generate Plot
    Id, _ = model.evaluate_disl(logA, logR, TI, Ibg, logScale, d_w0_deg)
    plt.plot(omega_deg, I_exp, 'o', ms=3, label="Raw Data")
    plt.plot(omega_deg, Id, '-', lw=2, color="red", label="Fit")
    plt.xlabel("omega (deg)")
    plt.ylabel("Intensity (counts)")
    plt.yscale("linear") # or log
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_fit(config)
