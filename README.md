# Simulations

We provide the code used to run the simulations discussed in Section 5 of our paper [Nash Equilibria in Games with Playerwise Concave Coupling Constraints: Existence and Computation](https://arxiv.org/abs/2509.14032). This includes the following scripts, which generate a 3D plot of the iterates' trajectory (for the 2-player cooperative game), as well as the Nash gaps and constraint values over time:

- `plot_coop.py`: cooperative game, see Figures 1 and 2,
- `plot_routing.py`: routing game, see Figure 6.

Simulations can be run by first installing the requirements via

```bash
pip install -r requirements.txt
```

and then running the scripts with

```bash
python plot_coop.py
python plot_routing.py
```

The code was tested with `Python 3.10.17` and the package versions given in `requirements.txt`. The experiments are lightweight and terminate within a few seconds on a standard laptop (no GPU or specialized computing infrastructure required).
