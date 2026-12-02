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
# Build system
# NPT equilibration
# NVT production run
# Save structures
#

from openmm.app import *
from openmm import *
from openmm.unit import *

# Build system

pdb = PDBFile(
    "LiCl_1m.pdb"
)

ff = ForceField(
    "amber14/tip4pfb.xml"
)

modeller = Modeller(
    pdb.topology,
    pdb.positions
)


box = 3.2

modeller.topology.setPeriodicBoxVectors(
(
    Vec3(box,0,0),
    Vec3(0,box,0),
    Vec3(0,0,box)
)*nanometer
)


modeller.addExtraParticles(ff)


system = ff.createSystem(
    modeller.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometer,
    constraints=HBonds
)


# NPT equilibration

system.addForce(

    MonteCarloBarostat(
        1*bar,
        300*kelvin
    )

)


integrator_npt = LangevinMiddleIntegrator(
    300*kelvin,
    1/picosecond,
    2*femtosecond
)


simulation_npt = Simulation(
    modeller.topology,
    system,
    integrator_npt
)


simulation_npt.context.setPositions(
    modeller.positions
)


simulation_npt.minimizeEnergy()


simulation_npt.context.setVelocitiesToTemperature(
    300*kelvin
)

simulation_npt.reporters.append(
    StateDataReporter(
        "npt_log.csv",
        1000,
        step=True,
        temperature=True,
        density=True,
        volume=True
    )
)

simulation_npt.step(50000)


state = simulation_npt.context.getState(
    getPositions=True,
    enforcePeriodicBox=True
)

a,b,c = state.getPeriodicBoxVectors()


volume = (
    a[0]*b[1]*c[2]
)


positions_eq = state.getPositions(
    asNumpy=True
)

with open(
    "equilibrated.pdb","w"
) as f:

    PDBFile.writeFile(
        simulation_npt.topology,
        positions_eq,
        f
    )


# NVT production run


system_nvt = ff.createSystem(
    modeller.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometer,
    constraints=HBonds
)

system_nvt.setDefaultPeriodicBoxVectors(
    a,b,c
)


integrator_nvt = LangevinMiddleIntegrator(
    300*kelvin,
    1/picosecond,
    2*femtosecond
)


simulation_nvt = Simulation(
    modeller.topology,
    system_nvt,
    integrator_nvt
)


simulation_nvt.context.setPositions(
    positions_eq
)

simulation_nvt.context.setVelocitiesToTemperature(
    300*kelvin
)

simulation_nvt.reporters.append(

    DCDReporter(
        "LiCl_1m.dcd",
        10
    )

)


simulation_nvt.reporters.append(
    StateDataReporter(
        "nvt_log.csv",
        1000,
        step=True,
        temperature=True,
        density=True
    )
)


simulation_nvt.step(500000)


state = simulation_nvt.context.getState(
    getPositions=True
)

final_positions = state.getPositions()


# Save structure

with open(
    "final.pdb","w"
) as f:

    PDBFile.writeFile(
        simulation_nvt.topology,
        final_positions,
        f
    )
    