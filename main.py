from gaussianFit import Gaussian
from dislocationPlot import calc_dislocation_density, rho_range, rho_table
import os

def create_gaussian(*args):
    gauss = Gaussian(args[0])
    gauss.solve_data()     
    gauss.display_data()
    gauss.display_graph()

if __name__ == '__main__':
    commands = {"createGaussian": create_gaussian, "singleDisloc": calc_dislocation_density, "rangeDisloc": rho_range, "rangeDislocM": rho_table, "QUIT": lambda: exit()}
    while True:
        prompt = input(">>> ").strip()
        if not prompt:
            continue
        parts = prompt.split(maxsplit=1)
        cmd = parts[0]
        args = parts[1:]
        try:
            commands[cmd](*args)
        except KeyError:
            print(f"Unknown command: {cmd}")
        except IndexError:
            print(f"Command '{cmd}' needs an argument")
        except Exception as exc:
            print("Error processing request:", exc)

