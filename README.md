# LiCl Quantum FELDS

Reference implementation accompanying:

**Quantum FELDS of Lithium-Ion Hydration:
Real-Space Quantum Probability Densities of the First Hydration Shell**

Manuscript submitted to Chemical Physics Letters.

## Overview

Quantum FELDS analysis of aqueous LiCl.

This workflow transforms classical molecular dynamics trajectories into quantum-state-dependent hydration structures through free-energy-landscape quantization.

## Repository Structure

MD/
    01_LiCl_MD.py

Extract/
    02_extract_hydration_coordinates.py

QuantumFELDS/
    03_quantumFELDS.py

Figures/
    Figures used in the manuscript.

The figures correspond to Figures 1–7 and Supplementary Figures S1–S3 of the accompanying manuscript.


## Workflow

LiCl_1m.pdb

↓

LiCl_MD.py

↓

LiCl_1m.dcd

↓

extract_hydration_coordinates.py

↓

rLiO4.npy

thetaLi4.npy

xyz_LiO.npy

↓

LiCl_quantumFELDS.py

↓

F(R3,Θ3)

Q1,Q2

ψ(Q)

ρ(x,y,z)

## Files

### MD
- LiCl_MD.py

### Coordinate Extraction
- extract_hydration_coordinates.py

### Quantum FELDS
- LiCl_quantumFELDS.py

## Output

- F(R3,Θ3)
- Q1, Q2
- Quantum wavefunctions
- Real-space quantum probability densities ρ(x,y,z)

## Requirements

- Python 3.11+
- OpenMM
- MDTraj
- NumPy
- SciPy
- Matplotlib
- PyVista
- VTK

## Citation

If you use this code, please cite:

N. Miura,
"Quantum FELDS of Lithium-Ion Hydration:
Real-Space Quantum Probability Densities of the First Hydration Shell"
(Chemical Physics Letters, submitted)

## License

MIT License
