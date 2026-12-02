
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
# - molecular trajectory analysis
# - free-energy landscape construction
# - Hessian analysis
# - effective-mass evaluation
# - Schrödinger-equation solution
# - projection of quantum probability densities
# - PyVista 3d projection
#

# %%

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
import pyvista as pv


# %%
# thetaLi4 読み込み

TH = np.load(
    "thetaLi4.npy"
)



# %%
# Theta3

Theta3 = (
    TH[:,:,0]
    +
    TH[:,:,1]
    +
    TH[:,:,2]
)/3



Theta3_flat = Theta3.flatten()



# %%
# rLiO4 読み込み

R = np.load(
    "rLiO4.npy"
)


# %%
# R3 作成

R3 = (
    R[:,:,0]
    +
    R[:,:,1]
    +
    R[:,:,2]
) / 3.0

R3_flat = R3.flatten()


# %%
# histgram 2d
#


P2d, r_edges, th_edges = np.histogram2d(
    R3.flatten(),
    Theta3.flatten(),
    bins=[100,100],
    density=True
)




# %%
# 中心座標

R_center = 0.5*(
    r_edges[:-1]
    +
    r_edges[1:]
)

TH_center = 0.5*(
    th_edges[:-1]
    +
    th_edges[1:]
)

# %%
# 自由エネルギー

kB = 0.008314
T = 300.0

F2d = (
    -kB*T
    *
    np.log(
        P2d + 1e-12
    )
)

F2d -= np.min(F2d)

# %%
# 平滑化

F2d_s = gaussian_filter(
    F2d,
    sigma=1.0
)


#
# 
# ヘシアン解析
#
#

# %%
# 極小探索

imin,jmin = np.unravel_index(
    np.argmin(F2d_s),
    F2d_s.shape
)


# %%
# 勾配
#

dR = (
    R_center[1]
    -
    R_center[0]
)

dTH = (
    TH_center[1]
    -
    TH_center[0]
)

FR,FTH = np.gradient(
    F2d_s,
    dR,
    dTH
)


FRR,FRTH = np.gradient(
    FR,
    dR,
    dTH
)

FTHR,FTHTH = np.gradient(
    FTH,
    dR,
    dTH
)

# %%
# ヘシアン
#

H = np.array([
    [
        FRR[imin,jmin],
        FRTH[imin,jmin]
    ],
    [
        FTHR[imin,jmin],
        FTHTH[imin,jmin]
    ]
])

# 対角化

eigvals,eigvecs = np.linalg.eigh(H)



# %%
# 極小点

R3_star = R_center[imin]
TH3_star = TH_center[jmin]

# %%
# 偏差座標
#

dR = (
    R3_flat
    -
    R3_star
)

dTH = (
    Theta3_flat
    -
    TH3_star
)

# %%
# 主軸座標
#

Q1 = (
    eigvecs[0,0]*dR
    +
    eigvecs[1,0]*dTH
)

Q2 = (
    eigvecs[0,1]*dR
    +
    eigvecs[1,1]*dTH
)


# %%
# ヒストグラム　P(Q1, Q2)
#

P2d_Q, Q1_edges, Q2_edges = np.histogram2d(
    Q1,
    Q2,
    bins=[100,100],
    density=True
)

plt.figure(figsize=(6,5))

plt.imshow(
    P2d_Q.T,
    origin="lower",
    aspect="auto"
)

plt.colorbar(
    label="P(Q1,Q2)"
)

plt.show()




# %%
# PMF
#

P,bins = np.histogram(
    Q1,
    bins=100,
    density=True
)

Q1_center = 0.5*(
    bins[:-1]
    +
    bins[1:]
)


P,bins = np.histogram(
    Q2,
    bins=100,
    density=True
)

Q2_center = 0.5*(
    bins[:-1]
    +
    bins[1:]
)



kB = 0.008314
T = 300.0

F2d_Q = (
    -kB*T
    * np.log(
        P2d_Q + 1e-12
    )
)

F2d -= np.min(F2d_Q)



# 
# 1次元のシュレディンガー方程式
#　Q1
#
#


# %%
# F(Q1)の一次元分布
#


kB = 0.008314
T = 300.0


P,bins = np.histogram(
    Q1,
    bins=100,
    density=True
)

Q1_center = 0.5*(
    bins[:-1]
    +
    bins[1:]
)

F_Q1 = (
    -kB*T
    * np.log(
        P + 1e-12
    )
)

F_Q1 -= np.min(F_Q1)



# %%
# SI単位に変換
#

V = F_Q1.copy()

V -= np.min(V)

NA = 6.02214076e23

V = (
    V*1000.0
    / NA
)

# %%
# 格子化
#

dq = (
    Q1_center[1]
    -
    Q1_center[0]
)

N = len(Q1_center)


#
#
# M_effを求めてシュレディンガー方程式を解く
#
#

# %%
# Q1の時間微分
#

dt = 2.0e-14

Q1_dot = np.gradient(
    Q1,
    dt
)


# %%
# 平均二乗速度
#

Q1dot2 = np.mean(
    Q1_dot**2
)

# %%
# 換算質量
#

kB = 1.380649e-23

T = 300.0

M_eff = (
    kB*T
    /
    Q1dot2
)



# %%
# potential
#

NA = 6.02214076e23

V = F_Q1.copy()

V -= np.min(V)

V = (
    V*1000.0
    / NA
)

# %%
# kinetic energy
#

hbar = 1.054571817e-34

prefactor = (
    hbar**2
    /
    (2*M_eff*dq**2)
)

# %%
# Hamiltonian
#

diag = np.full(
    N,
    2.0*prefactor
)

offdiag = np.full(
    N-1,
    -prefactor
)

H = np.diag(diag)

H += np.diag(
    offdiag,
    1
)

H += np.diag(
    offdiag,
    -1
)

H += np.diag(V)


# %%
# 固有値問題
#

E, psi = np.linalg.eigh(H)


# %%
# 波動関数の規格化
#

for n in range(4):

    norm = np.trapezoid(
        psi[:,n]**2,
        Q1_center
    )

    psi[:,n] /= np.sqrt(
        norm
    )



# %%
# 遷移周波数
#

c = 2.99792458e10

nu01 = (
    (E[1]-E[0])
    /
    (6.62607015e-34*c)
)



# %%
# 実空間射影 Q1
#

# 基底状態の波動関数

psi0_sq = psi[:,0]**2

# 重み　w

from scipy.interpolate import interp1d

fpsi = interp1d(
    Q1_center,
    psi[:,0]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)

# %%
# plot
#

R_center = 0.5*(
    r_edges[:-1]
    +
    r_edges[1:]
)

TH_center = 0.5*(
    th_edges[:-1]
    +
    th_edges[1:]
)



# %%
# 励起状態の波動関数 first
#

psi0_sq = psi[:,1]**2

# 重み　w

from scipy.interpolate import interp1d

fpsi = interp1d(
    Q1_center,
    psi[:,1]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)


# %%
# 励起状態の波動関数 Second
#

# 重み　w

from scipy.interpolate import interp1d

fpsi = interp1d(
    Q1_center,
    psi[:,2]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)


# %%
# 励起状態の波動関数 Third
#

# 重み　w

from scipy.interpolate import interp1d

fpsi = interp1d(
    Q1_center,
    psi[:,3]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)

#
#
# PyVista での3次元空間への射影
# Q1
#


# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q1_center,
    psi[:,0]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)

# %%
# 読み込み
#

XYZ = np.load(
    "xyz_LiO.npy"
)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)




#
# 第一励起状態
#

# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q1_center,
    psi[:,1]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)




#
# 第二励起状態
#

# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q1_center,
    psi[:,2]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)


#
# 第三励起状態
#

# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q1_center,
    psi[:,3]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q1)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)


# 
# 1次元のシュレディンガー方程式
#　Q2
#
#


# %%
# F(Q2)の一次元分布
#


kB = 0.008314
T = 300.0


P,bins = np.histogram(
    Q2,
    bins=100,
    density=True
)

Q2_center = 0.5*(
    bins[:-1]
    +
    bins[1:]
)

F_Q2 = (
    -kB*T
    * np.log(
        P + 1e-12
    )
)

F_Q2 -= np.min(F_Q2)





# %%
# SI単位に変換
#

V = F_Q2.copy()

V -= np.min(V)

NA = 6.02214076e23

V = (
    V*1000.0
    / NA
)

# %%
# 格子化
#

dq = (
    Q2_center[1]
    -
    Q2_center[0]
)

N = len(Q2_center)


#
#
# M_effを求めてシュレディンガー方程式を解く
#
#

# %%
# Q2の時間微分
#

dt = 2.0e-14

Q2_dot = np.gradient(
    Q2,
    dt
)


# %%
# 平均二乗速度
#

Q2dot2 = np.mean(
    Q2_dot**2
)


# %%
# 換算質量
#

kB = 1.380649e-23

T = 300.0

M_eff = (
    kB*T
    /
    Q2dot2
)



# %%
# potential
#

NA = 6.02214076e23

V = F_Q2.copy()

V -= np.min(V)

V = (
    V*1000.0
    / NA
)

# %%
# kinetic energy
#

hbar = 1.054571817e-34

prefactor = (
    hbar**2
    /
    (2*M_eff*dq**2)
)

# %%
# Hamiltonian
#

diag = np.full(
    N,
    2.0*prefactor
)

offdiag = np.full(
    N-1,
    -prefactor
)

H = np.diag(diag)

H += np.diag(
    offdiag,
    1
)

H += np.diag(
    offdiag,
    -1
)

H += np.diag(V)


# %%
# 固有値問題
#

E, psi = np.linalg.eigh(H)


# %%
# 波動関数の規格化
#

for n in range(4):

    norm = np.trapezoid(
        psi[:,n]**2,
        Q2_center
    )

    psi[:,n] /= np.sqrt(
        norm
    )



# %%
# 遷移周波数
#

c = 2.99792458e10

nu01 = (
    (E[1]-E[0])
    /
    (6.62607015e-34*c)
)



# %%
# 実空間射影 Q2
#

# 基底状態の波動関数

psi0_sq = psi[:,0]**2

# 重み　w

from scipy.interpolate import interp1d

fpsi = interp1d(
    Q2_center,
    psi[:,0]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# %%
# plot
#


R_center = 0.5*(
    r_edges[:-1]
    +
    r_edges[1:]
)

TH_center = 0.5*(
    th_edges[:-1]
    +
    th_edges[1:]
)




# %%
# 実空間射影 Q2
#
#
# 励起状態の波動関数

# 重み　w

from scipy.interpolate import interp1d

fpsi = interp1d(
    Q2_center,
    psi[:,1]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)


# %%
# 第２励起状態の波動関数

fpsi = interp1d(
    Q2_center,
    psi[:,2]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# %%
# histgram
#

P2, r_edges, th_edges = np.histogram2d(
    R3_flat,
    Theta3_flat,
    bins=[100,100],
    weights=w,
    density=True
)

# %%
# 第3励起状態の波動関数


from scipy.interpolate import interp1d

fpsi = interp1d(
    Q2_center,
    psi[:,3]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# 個々の Li の動力学的換算質量

kB = 1.380649e-23
T = 300.0

dt = 2.0e-14

for iLi in range(18):

    r = R3[:,iLi]

    r *= 1.0e-9

    rdot = np.gradient(
        r,
        dt
    )

    Meff = (
        kB*T
        /
        np.mean(
            rdot**2
        )
    )

#
#
# PyVista での3次元空間への射影
#
#


# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q2_center,
    psi[:,0]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# %%
# 読み込み
#

XYZ = np.load(
    "xyz_LiO.npy"
)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)



#
# 第一励起状態
#

# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q2_center,
    psi[:,1]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)

#
# 第二励起状態
#

# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q2_center,
    psi[:,2]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)


rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)

# %%
# (dx,dy,dz,w)
#

fpsi = interp1d(
    Q2_center,
    psi[:,3]**2,
    bounds_error=False,
    fill_value=0.0
)

w = fpsi(Q2)

# %%
# 重み付き三次元ヒストグラム
#

w3 = np.repeat(
    w,
    3
)



rho, edges = np.histogramdd(

    XYZ,

    bins=(500,500,500),

    weights=w3,

    density=True

)
