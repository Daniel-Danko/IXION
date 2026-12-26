"""Side-view comparison figures for the cloud run series (materials, coils).
Usage: python3 make_comparison_sideviews.py <ixion_fields dir> <dir with magnetron_v31_*_grid.fld> <out dir>
-> 25_material_sideviews.png/.pdf, 26_coil_sideviews.png/.pdf"""
import os, sys, glob, numpy as np, h5py, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
FD, FLD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
E_CH = 1.602176634e-19
STEEL, COPPER, COIL, DARK = "#7b8794", "#c27c3e", "#d9a066", "#1f2937"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#4b5563", "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 220, "savefig.bbox": "tight"})

def hardware(ax, target="#c27c3e"):
    parts = [(3,16,-48,-8,STEEL),(40,50,-48,-8,STEEL),(16,40,-48,-38,STEEL),(17,39,-37,-9,COIL),(55,70,-46,-14,COIL),
             (0,60,-8,-3,"#d6b48a"),(0,50,-3,0,target),(60,80,4,11,"#6b7280")]
    for r0,r1,z0,z1,c in parts:
        for s in (1,-1):
            ax.add_patch(Rectangle((r0 if s>0 else -r1, z0), r1-r0, z1-z0, fc=c, ec="#374151", lw=0.5, zorder=3))
    ax.add_patch(Rectangle((-3,-48),6,40,fc="#dbeafe",ec="none",zorder=3))

def fieldlines(setting):
    d = np.loadtxt(f"{FLD}/magnetron_v31_{setting}_grid.fld", comments="%")
    fr, fz = np.unique(d[:,0]), np.unique(d[:,2]); Bz = d[:,5].reshape(len(fr), len(fz)); f = Bz*fr[:,None]
    psi = np.vstack([np.zeros((1,len(fz))), np.cumsum(0.5*(f[1:]+f[:-1])*np.diff(fr)[:,None], axis=0)])
    return np.concatenate([-fr[:0:-1], fr]), fz, np.vstack([psi[:0:-1], psi])

def load(run):
    fn = sorted(glob.glob(f"{FD}/{run}_output/openpmd_*.h5"), key=lambda s: int(s.split("_")[-1][:-3]))[-1]
    h = h5py.File(fn); it = list(h["data"].keys())[0]; m = h[f"data/{it}/fields"]
    t = h[f"data/{it}"].attrs["time"]*1e6
    ne = -m["rho_electrons"][0]/E_CH; ne[:, 0] = ne[:, 1]          # axis cell: too few particles, show its neighbour
    dz, dr = m["phi"].attrs["gridSpacing"]; nz, nr = ne.shape
    zc = (np.arange(nz)+0.5)*dz*1e3; rc = (np.arange(nr)+0.5)*dr*1e3
    return t, np.concatenate([-rc[::-1], rc]), zc, np.hstack([ne[:, ::-1], ne])

def panel(fig, axs, cases, title, fname):
    for ax, (lab, run, setting, tcol) in zip(axs.flat, cases):
        t, r, z, ne = load(run)
        pc = ax.pcolormesh(r, z, np.clip(ne, 1e13, None), norm=LogNorm(1e14, 3e16), cmap="inferno", shading="auto", rasterized=True)
        fr, fz, psi = fieldlines(setting)
        ax.contour(fr, fz, psi.T, levels=np.linspace(psi.min(), psi.max(), 34)[1:-1], colors="white", linewidths=0.45, alpha=0.4,
                   negative_linestyles="solid")
        hardware(ax, tcol)
        iz, ir = np.unravel_index(np.argmax(ne), ne.shape)
        ax.set(xlim=(-80,80), ylim=(-50,96), aspect="equal"); ax.tick_params(labelsize=8)
        ax.set_title(f"{lab}", pad=4)
        ax.text(0.02, 0.97, f"t = {t:.1f} µs\npeak {ne.max():.1e} m⁻³ at z = {z[iz]:.1f} mm", transform=ax.transAxes, va="top",
                fontsize=8, color="white")
    for ax in axs[-1]: ax.set_xlabel("r [mm]")
    for ax in axs[:, 0]: ax.set_ylabel("z above target [mm]")
    fig.colorbar(pc, ax=axs, shrink=0.75, label="electron density n$_e$ [m$^{-3}$]")
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.savefig(f"{OUT}/{fname}.png"); fig.savefig(f"{OUT}/{fname}.pdf"); plt.close(fig); print("saved", fname)

P = "rzpic_20us_v31_c2m1450_shield_"
fig, axs = plt.subplots(2, 2, figsize=(11.5, 10.2), constrained_layout=True)
panel(fig, axs, [("Ag  (γ = 0.121)", P+"mat_ag", "c2m1450", "#c0c0c0"),
                 ("Cu  (γ = 0.096)", "rzpic_25us_v31_c2m1450_shield_z96_r8k", "c2m1450", "#c27c3e"),
                 ("Au  (γ = 0.067)", P+"mat_au", "c2m1450", "#d4a017"),
                 ("Pt  (γ = 0.032)", P+"mat_pt", "c2m1450", "#a8b5c4")],
      "Plasma above the target for four target materials (end of run, 8 kΩ, C1 +3000 / C2 −1450 At)", "25_material_sideviews")
fig, axs = plt.subplots(2, 2, figsize=(11.5, 10.2), constrained_layout=True)
panel(fig, axs, [("C1 +3000 / C2 −1450 At (operating)", "rzpic_25us_v31_c2m1450_shield_z96_r8k", "c2m1450", COPPER),
                 ("C2 −1200 At", P+"coil_c2m1200", "c2m1200", COPPER),
                 ("C2 −2100 At", P+"coil_c2m2100", "c2m2100", COPPER),
                 ("C1 +2000 / C2 −967 At (⅔ strength)", P+"coil_c1p2000", "c1p2000_c2m967", COPPER)],
      "Plasma above the target for four coil settings (end of run, Cu, 8 kΩ); white: field lines of each setting", "26_coil_sideviews")
