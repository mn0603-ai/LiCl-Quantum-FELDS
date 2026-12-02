# LiCl Quantum FELDS
Reference implementation for "Quantum FELDS of Lithium-Ion Hydration: Real-Space Quantum Probability Densities of the First Hydration Shell"

Manuscript submitted to
Chemical Physics Letters

Quantum FELDS analysis of aqueous LiCl.

The workflow consists of

MD simulation
→ hydration-coordinate extraction
→ free-energy landscape construction
→ Quantum FELDS
→ real-space quantum probability density.

Workflow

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

F(R3,Theta3)
Q1,Q2
ψ(Q)
ρ(x,y,z)
