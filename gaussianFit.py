import numpy as np
import matplotlib.pyplot as plt
from lmfit import Model, Parameters


class Gaussian:
    def __init__(self, filename):
        self.omega, self.intensity = np.loadtxt(filename, unpack=True)
        self.result, self.params = None, None

    def origin_gauss(x, A, xc, w, y0):
        return y0 + (A / (w * np.sqrt(np.pi / 2))) * np.exp(-2 * ((x - xc) / w) ** 2)
    
    def solve_data(self, equation=origin_gauss):
        """
        Fit object data to the given equation, defaulted to origin_gauss.
        """
        gmodel = Model(equation)

        # starting values
        y0_0 = self.intensity.min()
        xc_0 = self.omega[self.intensity.argmax()]
        w_0  = (self.omega.max() - self.omega.min()) / 20
        peak_height = self.intensity.max() - y0_0
        A_0  = peak_height * w_0 * np.sqrt(np.pi/2)

        # fit
        params = Parameters()
        params.add('A',  value=A_0,  min=0)
        params.add('xc', value=xc_0)
        params.add('w',  value=w_0,  min=0)
        params.add('y0', value=y0_0)

        result = gmodel.fit(self.intensity, params, x=self.omega)

        # save parameters
        self.result = result
        self.params = result.params

    def display_params(self):
        print(self.result.fit_report())
            
    def display_data(self):
        """
        Display parameter values and significant metrics
        """
        FWHM = 1.177410022 * self.params['w'].value # 2*sqrt(2*ln2)*σ, σ = w/2
        FWHM_err = 1.177410022 * self.params['w'].stderr

        print(f"A = {self.params['A'].value:10.5f} ± {self.params['A'].stderr:.5f}")
        print(f"xc = {self.params['xc'].value:10.5f} ± {self.params['xc'].stderr:.5f}")
        print(f"w = {self.params['w'].value:10.5f} ± {self.params['w'].stderr:.5f}")
        print(f"y0 = {self.params['y0'].value:10.5f} ± {self.params['y0'].stderr:.5f}")
        print(f"FWHM = {FWHM:10.5f}  ± {FWHM_err:.5f}°")
        print(f"Reduced chi square = {self.result.redchi:.4f}")
        print(f"R-square (COD)     = {self.result.rsquared:.5f}")

    def display_graph(self):
        """
        Display the raw data and Gaussian on one graph.
        """
        xfit = np.linspace(self.omega.min(), self.omega.max(), 1000)
        yfit = self.result.eval(x=xfit)
        plt.scatter(self.omega, self.intensity, s=1, marker='o', edgecolors='steelblue', label='data', zorder=3)
        plt.plot(xfit, yfit, lw=2,ls='-', color='black', label='Gaussian fit', zorder=4)
        plt.xlabel("omega (deg)")
        plt.ylabel("Intensity (counts)")
        plt.legend()
        plt.tight_layout()
        plt.show()