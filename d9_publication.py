"""
D9 Binary System — 1PN Analysis (Publication Version)
Extended analysis of Peißker et al. (2024), Nature Communications
https://doi.org/10.1038/s41467-024-54748-3

CHANGES FROM FINAL VERSION:
  - White background, colorblind-safe palette (viridis/cividis, no red/green)
  - Single uniform bar color for quenching chart
  - Bar value labels removed (range stated in caption instead)
  - Supertitle removed (caption handles explanation)
  - Inner rosette reduced to 1000 orbits for clarity
  - Arrow and annotation colors fixed for white background
  - 300 dpi output
  - Physics label corrected: a_in < a_crit → GR QUENCHED (not "VLK active")

Run: python3 d9_publication.py
Output: d9_publication.png + full terminal results
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ═══════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════
G       = 6.674e-11
c       = 3.0e8
M_sun   = 1.989e30
AU      = 1.496e11
pc_to_m = 3.086e16
year_s  = 365.25*24*3600
r2as    = (180/np.pi)*3600

# ═══════════════════════════════════════════════════════════════
# PARAMETERS — ALL FROM PEISSKER ET AL. 2024
# ═══════════════════════════════════════════════════════════════
M_D9a   = 2.80 * M_sun;   dM_D9a = 0.50 * M_sun
M_D9b   = 0.73 * M_sun;   dM_D9b = 0.14 * M_sun
M_bin   = M_D9a + M_D9b
dM_bin  = np.sqrt(dM_D9a**2 + dM_D9b**2)

M_sgr   = 4.0e6 * M_sun

# Inner binary
a_in    = 1.59 * AU;      da_in = 0.01 * AU
e_in    = 0.45;           de_in = 0.01
P_in_yr = 372.0/365.25;   P_in_s = P_in_yr * year_s

# Outer orbit — from paper values
a_out    = 44e-3 * pc_to_m     # 44 mpc → 9076 AU
a_out_AU = a_out / AU
e_out    = 0.32
P_out_s  = 2*np.pi * np.sqrt(a_out**3 / (G*M_sgr))  # Kepler
P_out_yr = P_out_s / year_s

# GRAVITY parameters
sigma_GRAVITY = 100.0    # µas/epoch for D9 at K~16.8, crowded field
D_GC_kpc      = 8.0
AU_to_uas     = 1e3 / D_GC_kpc    # 125 µas per AU at 8 kpc

# ═══════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def schwarzschild(M, a, e):
    return (6*np.pi*G*M) / (a * c**2 * (1 - e**2))

def omega_gr(M, a, e):
    return (3*(G*M)**1.5) / (c**2 * a**2.5 * (1 - e**2))

def omega_vlk(M_out, M_tot, a_in, a_out, P_out_s):
    return (M_out/M_tot) * (a_in/a_out)**3 * (2*np.pi/P_out_s)

def quench_ratio(M, a, e):
    og = omega_gr(M, a, e)
    ov = omega_vlk(M_sgr, M_sgr+M, a, a_out, P_out_s)
    return og / ov

# ═══════════════════════════════════════════════════════════════
# CALC 1 — OUTER ORBIT PRECESSION
# ═══════════════════════════════════════════════════════════════
dphi_out        = schwarzschild(M_sgr, a_out, e_out)
dphi_out_asec   = dphi_out * r2as
dphi_out_uas_yr = dphi_out_asec / P_out_yr * 1e6

# ═══════════════════════════════════════════════════════════════
# CALC 2 — INNER BINARY PRECESSION
# ═══════════════════════════════════════════════════════════════
dphi_in         = schwarzschild(M_bin, a_in, e_in)
dphi_in_uas_orb = dphi_in * r2as * 1e6
dphi_in_uas_yr  = (dphi_in * r2as) / P_in_yr * 1e6

# ═══════════════════════════════════════════════════════════════
# CALC 3 — GR QUENCHING ±1σ ALL PARAMETERS
# ratio = omega_GR / omega_VLK
# ratio > 1 → GR faster → VLK quenched → merger scenario invalid
# ratio < 1 → VLK faster → VLK active → merger scenario valid
# ═══════════════════════════════════════════════════════════════
og_central    = omega_gr(M_bin, a_in, e_in)
ov_central    = omega_vlk(M_sgr, M_sgr+M_bin, a_in, a_out, P_out_s)
ratio_central = og_central / ov_central

cases = {
    'Central' : (M_bin,        a_in,       e_in),
    '+1σ M'   : (M_bin+dM_bin, a_in,       e_in),
    '-1σ M'   : (M_bin-dM_bin, a_in,       e_in),
    '+1σ a'   : (M_bin,        a_in+da_in, e_in),
    '-1σ a'   : (M_bin,        a_in-da_in, e_in),
    '+1σ e'   : (M_bin,        a_in,       e_in+de_in),
    '-1σ e'   : (M_bin,        a_in,       e_in-de_in),
    'Worst'   : (M_bin-dM_bin, a_in+da_in, e_in-de_in),
    'Best'    : (M_bin+dM_bin, a_in-da_in, e_in+de_in),
}
ratios = {k: quench_ratio(*v) for k, v in cases.items()}

# ═══════════════════════════════════════════════════════════════
# CALC 4 — OCTUPOLE PARAMETER
# ═══════════════════════════════════════════════════════════════
eps_oct = ((M_D9a - M_D9b)/(M_D9a + M_D9b)) * (a_in/a_out) * (e_out/(1-e_out**2))

# ═══════════════════════════════════════════════════════════════
# CALC 5 — CRITICAL SEMI-MAJOR AXIS a_crit
# ═══════════════════════════════════════════════════════════════
lhs_coeff = 3*(G*M_bin)**1.5 / (c**2*(1-e_in**2))
rhs_coeff = (M_sgr/(M_sgr+M_bin)) * (2*np.pi/P_out_s) / a_out**3
a_crit    = (lhs_coeff / rhs_coeff)**(1/5.5)
a_crit_AU = a_crit / AU

# ═══════════════════════════════════════════════════════════════
# CALC 6 — GRAVITY DETECTABILITY (chord method)
# ═══════════════════════════════════════════════════════════════
r_apo_out  = a_out * (1 + e_out)
N_orb_arr  = np.linspace(0, 20, 4000)
T_arr      = N_orb_arr * P_out_yr
phi_acc    = N_orb_arr * dphi_out
res_chord  = 2 * r_apo_out * np.abs(np.sin(phi_acc/2)) / AU * AU_to_uas

thresh_1s  = sigma_GRAVITY
thresh_5s  = 5 * sigma_GRAVITY
idx_1s     = np.where(res_chord >= thresh_1s)[0]
idx_5s     = np.where(res_chord >= thresh_5s)[0]
T_cross_1s = T_arr[idx_1s[0]] if len(idx_1s) else None
T_cross_5s = T_arr[idx_5s[0]] if len(idx_5s) else None

# ═══════════════════════════════════════════════════════════════
# CALC 7 — RV APSIDAL DRIFT
# ═══════════════════════════════════════════════════════════════
dt_shift_s = (dphi_in * P_in_s) / (2*np.pi)
v_orb      = 2*np.pi * a_in / P_in_s
rv_needed  = v_orb * (dt_shift_s / P_in_s)
eris_prec  = 15000.0
shortfall  = eris_prec / rv_needed

# ═══════════════════════════════════════════════════════════════
# PRINT ALL RESULTS
# ═══════════════════════════════════════════════════════════════
sep = "="*65
print(sep)
print("  D9 BINARY — 1PN ANALYSIS (PUBLICATION VERSION)")
print("  Extended from Peißker et al. (2024), Nat. Commun.")
print(sep)
print(f"\n  a_out={a_out_AU:.0f} AU | e_out={e_out} | P_out={P_out_yr:.1f} yr | e_in={e_in}\n")

print(f"[CALC 1] OUTER ORBIT PRECESSION (D9 around Sgr A*)")
print(f"         {dphi_out_asec:.3f} arcsec/orbit | {dphi_out_uas_yr:.0f} µas/yr")

print(f"\n[CALC 2] INNER BINARY PRECESSION (D9b around D9a, e=0.45)")
print(f"         {dphi_in_uas_orb:.0f} µas/orbit | {dphi_in_uas_yr:.0f} µas/yr")

print(f"\n[CALC 3] GR QUENCHING CHECK (Liu, Munoz & Lai 2015)")
print(f"         omega_GR  = {og_central:.4e} rad/s")
print(f"         omega_VLK = {ov_central:.4e} rad/s")
print(f"         {'Case':<10} {'Ratio':>12}   Status")
print(f"         {'-'*45}")
for name, r in ratios.items():
    status = "GR QUENCHED" if r > 1 else "VLK ACTIVE"
    print(f"         {name:<10} {r:>12.3e}   {status}")
print(f"         → All cases: GR quenching suppresses VLK.")
print(f"           Merger timescale ~10^6 yr is not self-consistent at 1PN order.")

print(f"\n[CALC 4] OCTUPOLE PARAMETER")
print(f"         eps_oct = {eps_oct:.3e}")
print(f"         → {'Negligible. Quadrupole analysis sufficient.' if eps_oct < 0.01 else 'NON-NEGLIGIBLE.'}")

print(f"\n[CALC 5] CRITICAL SEMI-MAJOR AXIS")
print(f"         a_crit = {a_crit_AU:.2f} AU  (where omega_GR = omega_VLK)")
print(f"         a_in   = {a_in/AU:.2f} AU")
print(f"         a_in < a_crit: D9 is INSIDE GR-quenched zone.")
print(f"         VLK eccentricity oscillations are suppressed.")

print(f"\n[CALC 6] GRAVITY DETECTABILITY")
print(f"         Precision (K~16.8, crowded): {sigma_GRAVITY} µas/epoch")
if T_cross_1s: print(f"         1σ crossing: {T_cross_1s:.0f} yr")
if T_cross_5s: print(f"         5σ crossing: {T_cross_5s:.0f} yr")
else: print(f"         5σ not reached within 20 outer orbits.")
print(f"         → Not a near-term observational target.")

print(f"\n[CALC 7] RV APSIDAL DRIFT")
print(f"         Timing shift per orbit: {dt_shift_s:.2f} s")
print(f"         RV precision needed:   {rv_needed:.5f} m/s")
print(f"         ERIS precision:        {eris_prec:.0f} m/s")
print(f"         Shortfall:             {shortfall:.2e}x")
print(f"         → Not accessible with any foreseeable instrument.")
print(f"\n{sep}")

# ═══════════════════════════════════════════════════════════════
# FIGURE — PUBLICATION VERSION
# White background, colorblind-safe, no supertitle
# ═══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor('white')           # CHANGED: was '#0d1117'
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.38)
ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[0,1])
ax3 = fig.add_subplot(gs[1,0])
ax4 = fig.add_subplot(gs[1,1])

# CHANGED: all axes white background, black text
for ax in [ax1, ax2, ax3, ax4]:
    ax.set_facecolor('white')
    ax.tick_params(colors='black')
    ax.xaxis.label.set_color('black')
    ax.yaxis.label.set_color('black')
    ax.title.set_color('black')
    for sp in ax.spines.values(): sp.set_color('#333333')
    ax.grid(True, alpha=0.3, color='#cccccc', linewidth=0.5)

th = np.linspace(0, 2*np.pi, 1200)

# ── PANEL 1: Outer orbit apoapsis drift ──────────────────────
N_show     = 10
ro         = a_out*(1-e_out**2) / (1+e_out*np.cos(th))
colors_out = plt.cm.viridis(np.linspace(0.1, 0.85, N_show))  # CHANGED: plasma→viridis
apo_idx    = np.argmin(np.abs(th - np.pi))

apo_x, apo_y = [], []
for i in range(N_show):
    om    = i * dphi_out
    xo    = ro*np.cos(th+om)/AU
    yo    = ro*np.sin(th+om)/AU
    lbl   = 'Newtonian (orbit 1)' if i==0 else (f'1PN (orbit {N_show})' if i==N_show-1 else None)
    lw    = 1.8 if i in [0, N_show-1] else 0.6
    alpha = 1.0 if i in [0, N_show-1] else 0.35
    ax1.plot(xo, yo, color=colors_out[i], lw=lw, alpha=alpha, label=lbl,
             zorder=5 if i==0 else 3)
    apo_x.append(xo[apo_idx])
    apo_y.append(yo[apo_idx])

drift_AU  = np.sqrt((apo_x[-1]-apo_x[0])**2 + (apo_y[-1]-apo_y[0])**2)
drift_uas = drift_AU * AU_to_uas

ax1.annotate('', xy=(apo_x[-1], apo_y[-1]), xytext=(apo_x[0], apo_y[0]),
             arrowprops=dict(arrowstyle='->', color='#E07B00', lw=2.0))  # CHANGED: gold→amber
ax1.text(apo_x[0]-3500, apo_y[0]+400,
         f'GR drift:\n{drift_uas:.0f} $\\mu$as\n({N_show}$\\times${P_out_yr:.0f} yr)',
         color='#E07B00', fontsize=8, zorder=15,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                   edgecolor='#E07B00', alpha=0.9))                      # CHANGED: dark box→white
ax1.plot(0, 0, '*', color='#E07B00', ms=12, zorder=10, label='Sgr A*')  # CHANGED: gold→amber
ax1.set_xlabel('x (AU)'); ax1.set_ylabel('y (AU)')
ax1.set_title(f'Outer Orbit: GR Apoapsis Drift\n'
              f'10 orbits ({10*P_out_yr:.0f} yr), $\\Delta\\phi={dphi_out_asec:.2f}$\"/orbit')
ax1.legend(fontsize=8, loc='lower right', framealpha=0.9)                # CHANGED: dark legend→clean

# ── PANEL 2: Inner binary rosette ────────────────────────────
# CHANGED: 1000 orbits max (was 8000), cividis colormap (colorblind-safe)
N_inner   = 1000
ri        = a_in*(1-e_in**2) / (1+e_in*np.cos(th))
colors_in = plt.cm.cividis(np.linspace(0.05, 0.95, N_inner))            # CHANGED: inferno→cividis
step      = max(1, N_inner//300)

for i in range(0, N_inner, step):
    om = i * dphi_in
    ax2.plot(ri*np.cos(th+om)/AU, ri*np.sin(th+om)/AU,
             color=colors_in[i], alpha=0.22, lw=0.4)

ax2.plot(ri*np.cos(th)/AU, ri*np.sin(th)/AU,
         '#1a6faf', lw=2, label='Orbit 1 (Newtonian)', zorder=5)         # CHANGED: blue
om_last = (N_inner-1)*dphi_in
ax2.plot(ri*np.cos(th+om_last)/AU, ri*np.sin(th+om_last)/AU,
         '#E07B00', lw=2, label=f'Orbit {N_inner} (1PN)', zorder=5)      # CHANGED: amber
ax2.plot(0, 0, '*', color='#333333', ms=8, zorder=10, label='D9a')       # CHANGED: dark
ax2.set_xlabel('x (AU)'); ax2.set_ylabel('y (AU)')
ax2.set_title(f'Inner Binary Rosette: {N_inner} orbits (~{N_inner*P_in_yr:.0f} yr)\n'
              f'$\\Delta\\phi={dphi_in_uas_orb:.0f}$ $\\mu$as/orbit, $e={e_in}$')
ax2.legend(fontsize=8, framealpha=0.9)                                    # CHANGED: dark legend→clean

# ── PANEL 3: GRAVITY detectability ───────────────────────────
ax3.plot(T_arr, res_chord, color='#1a6faf', lw=2,                        # CHANGED: red→blue
         label='|1PN $-$ Keplerian| chord at apoapsis')
ax3.axhline(sigma_GRAVITY, color='#E07B00', ls='--', lw=1.5,             # CHANGED: gold→amber
            label=f'GRAVITY K$\\sim$16.8 ({sigma_GRAVITY} $\\mu$as/epoch)')
ax3.axhline(5*sigma_GRAVITY, color='#CC3311', ls=':', lw=1.5,            # CHANGED: to red-orange
            label=f'5$\\sigma$ threshold ({5*sigma_GRAVITY} $\\mu$as)')
ax3.fill_between(T_arr, res_chord, alpha=0.12, color='#1a6faf')          # CHANGED: match line

if T_cross_1s:
    ax3.axvline(T_cross_1s, color='#E07B00', ls=':', lw=1.0, alpha=0.8,  # CHANGED
                label=f'1$\\sigma$ crossing @ {T_cross_1s:.0f} yr')
if T_cross_5s:
    ax3.axvline(T_cross_5s, color='#CC3311', ls='--', lw=1.3,            # CHANGED
                label=f'5$\\sigma$ crossing @ {T_cross_5s:.0f} yr')

for n in range(1, 21):
    t = n*P_out_yr
    if t <= T_arr[-1]:
        ax3.axvline(t, color='#cccccc', lw=0.5, alpha=0.6)               # CHANGED: visible on white

ax3.set_xlabel('Time (years)'); ax3.set_ylabel('Positional offset ($\\mu$as)')
title_3 = (f'GRAVITY Detectability\n'
           f'1$\\sigma$ @ {T_cross_1s:.0f} yr, 5$\\sigma$ @ {T_cross_5s:.0f} yr (not near-term)'
           if T_cross_5s else 'GRAVITY Detectability: not achieved in 20 orbits')
ax3.set_title(title_3)
ax3.legend(fontsize=7.5, framealpha=0.9)
ax3.set_xlim(0, T_arr[-1])

# ── PANEL 4: a_crit vs a_in comparison across all uncertainty cases ──
# Shows the actual physical gap, not a log-ratio bar chart
# Every case: a_in stays at 1.59 AU, a_crit computed from varied params

case_labels = list(cases.keys())
a_crit_cases = []
for M, a, e in cases.values():
    lhs = 3*(G*M)**1.5 / (c**2*(1-e**2))
    rhs = (M_sgr/(M_sgr+M)) * (2*np.pi/P_out_s) / a_out**3
    a_crit_cases.append((lhs/rhs)**(1/5.5) / AU)

a_in_cases = [v[1]/AU for v in cases.values()]  # a_in in AU for each case

x = np.arange(len(case_labels))
width = 0.35

bars_crit = ax4.bar(x - width/2, a_crit_cases, width,
                    color='#1a6faf', alpha=0.85, edgecolor='#333333',
                    linewidth=0.6, label='$a_{\\rm crit}$ (AU)')
bars_ain  = ax4.bar(x + width/2, a_in_cases, width,
                    color='#E07B00', alpha=0.85, edgecolor='#333333',
                    linewidth=0.6, label='$a_{\\rm in}$ (AU)')

ax4.set_ylabel('Semi-major axis (AU)')
ax4.set_title('GR quenching: $a_{\\rm crit}$ vs $a_{\\rm in}$\n'
              f'$a_{{\\rm crit}}$ exceeds $a_{{\\rm in}}$ by factor ~17 in all cases')
ax4.set_xticks(x)
ax4.set_xticklabels(case_labels, rotation=35, ha='right')
ax4.legend(fontsize=8, framealpha=0.9)

# annotation showing the gap factor
ax4.text(0.02, 0.97,
         f'Min ratio $a_{{\\rm crit}}/a_{{\\rm in}}$: {min(a_crit_cases)/min(a_in_cases):.0f}x\n'
         f'GR quenching confirmed\nin all 9 parameter cases',
         transform=ax4.transAxes, ha='left', va='top',
         fontsize=8, color='#1a6faf',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                   edgecolor='#1a6faf', alpha=0.95))

plt.savefig('d9_publication.png', dpi=300,                               # CHANGED: 150→300 dpi
            bbox_inches='tight', facecolor='white')                       # CHANGED: dark→white
print("Saved: d9_publication.png")
plt.show()
