"""Hertz validation plots of the half-space contact (pi-BEM Driver<3>/Half-space contact).

Usage: python scripts/plot_hertz_contact.py <stem> [<stem> ...]   (stem = Output file name)
Writes <first stem>_hertz.png: pressure profile at the largest indentation and F(delta).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

stems = sys.argv[1:] or ['contact']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

p = np.genfromtxt(stems[0] + '_contact_pressure.csv', delimiter=',', names=True)
u, v, r = p['u'], p['v'], p['r']
h = np.min(np.diff(np.unique(u)))
line = np.abs(v - v[np.argmin(np.abs(v))]) < h / 2   # cells on the row through the centre
order = np.argsort(u[line])
rr = np.linspace(0, r.max(), 400)
table = np.genfromtxt(stems[0] + '_contact.txt', dtype=None, encoding=None)
E, R = None, None
with open(stems[0] + '_contact.txt') as fh:
    head = fh.readline()
E = float(head.split('E* ')[1].split(',')[0]); R = float(head.split('R ')[1].split(',')[0])
delta = max(row[0] for row in table)
a = np.sqrt(R * delta); p0 = 2 * E * a / (np.pi * R)
x = np.linspace(-r.max(), r.max(), 800)
ax1.plot(x, np.where(np.abs(x) < a, p0 * np.sqrt(np.clip(1 - x**2 / a**2, 0, None)), 0), 'k-', lw=1.5, label='Hertz')
ax1.plot(u[line][order], p['pressure_exact_gap'][line][order], 'o', ms=3.5, mfc='none', label='BEM half-space, exact gap')
ax1.plot(u[line][order], p['pressure_screened_gap'][line][order], '.', ms=4, label='BEM half-space, screened gap')
ax1.set_xlabel('x (row through the contact centre)'); ax1.set_ylabel('pressure p')
ax1.set_title(f'pressure at indentation {delta:g}'); ax1.legend(fontsize=8)

dd = np.logspace(np.log10(min(row[0] for row in table) / 1.5), np.log10(delta * 1.5), 100)
ax2.loglog(dd, 4 / 3 * E * np.sqrt(R) * dd**1.5, 'k-', lw=1.2, label='Hertz  F = 4/3 E* R^1/2 δ^3/2')
markers = ['o', 's', '^', 'v', 'D']
for k, stem in enumerate(stems):
    t = np.genfromtxt(stem + '_contact.txt', dtype=None, encoding=None)
    for var, style in (('exact', dict(mfc='none')), ('screened', {})):
        rows = [row for row in t if row[1] == var]
        ax2.loglog([row[0] for row in rows], [row[2] for row in rows], markers[k % 5], ls='', ms=6 if var == 'exact' else 3.5,
                   label=f'{stem}, {var} gap', **style)
ax2.set_xlabel('indentation δ'); ax2.set_ylabel('force F'); ax2.legend(fontsize=7); ax2.set_title('force against indentation')
fig.tight_layout()
fig.savefig(stems[0] + '_hertz.png', dpi=130)
print('wrote', stems[0] + '_hertz.png')
