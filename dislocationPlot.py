import math
import matplotlib.pyplot as plt

def calc_dislocation_density():
    try:
        fwhm_instr_deg = float(input("Instrumental FWHM (deg): "))
        fwhm_exp_deg = float(input("Experimental FWHM (deg): "))
        b_ang = float(input("Burgers vector: "))
    except ValueError:
        print("Invalid Input.")
        return
    deg2rad = math.pi / 180.0
    fwhm_instr_rad = fwhm_instr_deg * deg2rad
    fwhm_exp_rad = fwhm_exp_deg * deg2rad
    fwhm_disl_sq = fwhm_exp_rad**2 - fwhm_instr_rad**2
    if fwhm_disl_sq <= 0:
        print("Negative Square Root Error.")
        return

    N_cm2 = fwhm_disl_sq / (4.35 * b_ang**2) * 1e16
    print(f"N = {N_cm2:.3e} cm⁻²")

def rho_range():
    try:
        fwhm_instr = float(input("Instrumental FWHM (deg): "))
        start_exp  = float(input("Start experimental FWHM (deg): "))
        end_exp    = float(input("End experimental FWHM (deg): "))
        step_exp   = float(input("Step (deg): "))
        b_ang      = float(input("Burgers vector: "))
    except ValueError:
        return
    if step_exp <= 0 or end_exp < start_exp:
        return

    deg2rad   = math.pi / 180.0
    beta_i_sq = (fwhm_instr * deg2rad) ** 2
    coeff     = 1e16 / (4.35 * b_ang**2)

    fwhm_vals, rho_vals = [], []
    e = start_exp
    col = 15
    print(f"{'FWHM(deg)':<{col}}ρ (cm⁻²)")
    while e <= end_exp + 1e-12:
        beta_e_sq = (e * deg2rad) ** 2
        beta_d_sq = beta_e_sq - beta_i_sq
        if beta_d_sq > 0:
            rho_cm2 = beta_d_sq * coeff
            print(f"{e:<{col}.5f}{rho_cm2:.3e}")
            fwhm_vals.append(e)
            rho_vals.append(rho_cm2)
        else:
            print(f"{e:<{col}.5f}{'—'}")
        e += step_exp

    if rho_vals:
        plt.figure(figsize=(5,3.5))
        plt.plot(fwhm_vals, rho_vals, marker='o')
        plt.yscale('log')
        plt.xlabel("FWHM (deg)")
        plt.ylabel("ρ (cm⁻²)")
        plt.title("Dislocation density vs FWHM")
        plt.tight_layout()
        plt.show()

def rho_table():
    try:
        fwhm_instr = float(input("Instrumental FWHM (deg): "))
        start_exp = float(input("Start experimental FWHM (deg): "))
        end_exp = float(input("End experimental FWHM (deg): "))
        step_exp = float(input("Step (deg): "))
        b_ang = float(input("Burgers vector: "))
        M_values = [float(x) for x in input("M values (space-separated, e.g. 10 20 40): ").split()]
    except ValueError:
        return

    if step_exp <= 0 or end_exp < start_exp or not M_values:
        return

    deg2rad = math.pi / 180.0
    beta_i_sq = (fwhm_instr * deg2rad)**2
    base_coef = 1e16 / b_ang**2
    m_coef = {M: 36 / (math.log(M)+2.4)**2 * base_coef for M in M_values}

    # storage for plotting
    fwhm_list = []
    rho_series = {M: [] for M in M_values}

    # table header
    col = 15
    header = f"{'FWHM(deg)':<{col}}"
    for M in M_values:
        header += f"M={M:<{col-2}.6g}"
    print(header)

    # iterate over FWHM range
    e = start_exp
    while e <= end_exp + 1e-12:
        beta_e_sq = (e * deg2rad)**2
        beta_d_sq = beta_e_sq - beta_i_sq
        row = f"{e:<{col}.5f}"
        fwhm_list.append(e)

        for M in M_values:
            if beta_d_sq > 0:
                rho = beta_d_sq * m_coef[M]
                row += f"{rho:<{col}.3e}"
                rho_series[M].append(rho)
            else:
                row += f"{'—':^{col}}"
                rho_series[M].append(math.nan)
        print(row)
        e += step_exp

    # plot
    plt.figure(figsize=(6,4))
    for M, rho_vals in rho_series.items():
        plt.plot(fwhm_list, rho_vals, marker='o', label=f"M={M}")
    plt.yscale('log')
    plt.xlabel("FWHM (deg)")
    plt.ylabel("TDD (cm⁻²)")
    plt.title("Threading Dislocation Density vs FWHM")
    plt.legend()
    plt.tight_layout()
    plt.show()