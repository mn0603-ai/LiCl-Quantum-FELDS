
"""
LiCl Quantum FELDS

Reference implementation accompanying:

Quantum FELDS of Lithium-Ion Hydration: 
Real-Space Quantum Probability Densities 
of the First Hydration Shell

Author:
Nobuhiro Miura
Ritsumeikan University
"""

# Quantum FELDS analysis code used in the present work.

# The code includes:
# Construct R4, Theta4 and Li-centered coordinates
#

# R : r1,r2,r3,r4
# TH : theta1,theta2,theta3,theta4
# XYZ : Li-centered oxygen coordinates

# For very large trajectories,
# md.iterload() is recommended.



import mdtraj as md
import numpy as np


def calc_theta(
    Li_pos,
    O_index,
    xyz,
    O_to_water
):

    O,H1,H2 = O_to_water[O_index]

    Opos  = xyz[O]
    H1pos = xyz[H1]
    H2pos = xyz[H2]

    mu = (
        (H1pos+H2pos)/2
        -
        Opos
    )

    rvec = (
        Opos
        -
        Li_pos
    )

    costh = (
        np.dot(rvec,mu)
        /
        (
            np.linalg.norm(rvec)
            *
            np.linalg.norm(mu)
        )
    )

    costh = np.clip(
        costh,
        -1.0,
        1.0
    )

    return np.arccos(
        costh
    )

traj = md.load(
    "LiCl_1m.dcd",
    top="equilibrated.pdb"
)


top = traj.topology


O_idx = [
    atom.index
    for atom in top.atoms
    if atom.name == "O"
]

Li_idx = [
    atom.index
    for atom in top.atoms
    if atom.name == "LI"
]



R = np.zeros(
    (
        traj.n_frames,
        len(Li_idx),
        4
    )
)

TH = np.zeros(
    (
        traj.n_frames,
        len(Li_idx),
        4
    )
)

water_list = []

for residue in top.residues:

    if residue.name == "HOH":

        atoms = list(
            residue.atoms
        )

        O  = atoms[0].index
        H1 = atoms[1].index
        H2 = atoms[2].index

        water_list.append(
            [O,H1,H2]
        )


O_to_water = {}

for water in water_list:

    O = water[0]

    O_to_water[O] = water



XYZ = []

for iframe in range(
    traj.n_frames
):

    xyz = traj.xyz[iframe]

    for iLi, Li in enumerate(Li_idx):

        Li_pos = xyz[Li]

        dist_list = []

        for O in O_idx:

            d = xyz[O] - Li_pos

            r = np.linalg.norm(d)

            dist_list.append((r,O))

        dist_list.sort(
            key=lambda x:x[0]
        )

        r1,O1 = dist_list[0]
        r2,O2 = dist_list[1]
        r3,O3 = dist_list[2]
        r4,O4 = dist_list[3]

        R[iframe,iLi,0] = r1
        R[iframe,iLi,1] = r2
        R[iframe,iLi,2] = r3
        R[iframe,iLi,3] = r4


        TH[iframe,iLi,0] = calc_theta(
            Li_pos,
            O1,
            xyz,
            O_to_water
        )

        TH[iframe,iLi,1] = calc_theta(
            Li_pos,
            O2,
            xyz,
            O_to_water
        )

        TH[iframe,iLi,2] = calc_theta(
            Li_pos,
            O3,
            xyz,
            O_to_water
        )

        TH[iframe,iLi,3] = calc_theta(
            Li_pos,
            O4,
            xyz,
            O_to_water
        )

        for Oi in [O1,O2,O3]:

            O,H1,H2 = O_to_water[Oi]

            Opos = xyz[O]

            d = Opos - Li_pos

            box = traj.unitcell_lengths[iframe]

            d -= box*np.round(d/box)

            XYZ.append(d)


R = np.array(R)
TH = np.array(TH)

np.save(
    "rLiO4.npy",
    R
)

np.save(
    "thetaLi4.npy",
    TH
)

XYZ = np.array(XYZ)

np.save(
    "xyz_LiO.npy",
    XYZ
)
