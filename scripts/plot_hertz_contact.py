"""Hertz validation plots of the contact studies (pi-BEM Driver<3>/Contact).

Usage: python scripts/plot_hertz_contact.py <stem> [<stem> ...]   (stem = Output file name)
         writes <first stem>_hertz.png (Elastic model = half-space);
       python scripts/plot_hertz_contact.py --kelvin <stem> [...]
         writes <stem>_kelvin_hertz.png (Elastic model = kelvin).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_half_space(stems):
    """Pressure on the row through the contact centre at the largest
    indentation, and F(delta), against Hertz."""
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



def plot_kelvin(stem):
    """Pressure of the cells against their distance from the contact point,
    with Hertz at the computed force; force against indentation."""
    p = np.genfromtxt(stem + '_kelvin_contact_pressure.csv', delimiter=',', names=True)
    with open(stem + '_kelvin_contact.txt') as fh:
        head = fh.readline()
    E = float(head.split('E* ')[1].split(',')[0]); R = float(head.split('R ')[1].split(',')[0])
    t = np.genfromtxt(stem + '_kelvin_contact.txt', dtype=None, encoding=None)
    F = max(row[2] for row in t if row[1] == 'exact')
    a = (3 * F * R / (4 * E)) ** (1 / 3); p0 = 3 * F / (2 * np.pi * a * a)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    rr = np.linspace(0, p['r'].max(), 400)
    ax1.plot(rr, np.where(rr < a, p0 * np.sqrt(np.clip(1 - rr**2 / a**2, 0, None)), 0), 'k-', lw=1.5, label='Hertz at the computed force')
    ax1.plot(p['r'], p['pressure_exact_gap'], 'o', ms=3, mfc='none', label='Kelvin BEM, exact gap')
    ax1.plot(p['r'], p['pressure_screened_gap'], '.', ms=2.5, label='Kelvin BEM, screened gap (A)')
    if 'pressure_normalised_gap_and_normal' in p.dtype.names:
        ax1.plot(p['r'], p['pressure_normalised_gap_and_normal'], 'x', ms=2.5,
                 label='Kelvin BEM, d/|grad d| and field normal (B)')
    ax1.set_xlabel('distance from the contact point r'); ax1.set_ylabel('pressure p')
    ax1.set_title(f'finite sphere, force {F:.3g}'); ax1.legend(fontsize=8)
    d = np.array([row[0] for row in t if row[1] == 'exact']); f = np.array([row[2] for row in t if row[1] == 'exact'])
    dd = np.logspace(np.log10(d.min() / 1.5), np.log10(d.max() * 1.5), 100)
    ax2.loglog(dd, 4 / 3 * E * np.sqrt(R) * dd**1.5, 'k-', lw=1.2, label='Hertz F(δ), radius R* of the header')
    ax2.loglog(d, f, 'o', mfc='none', label='Kelvin BEM, exact gap')
    for var, mark in (('screened', '.'), ('normalised+normal', 'x')):
        rows = [row for row in t if row[1] == var]
        if rows:
            ax2.loglog([row[0] for row in rows], [row[2] for row in rows], mark,
                       label=f'Kelvin BEM, {var}')
    ax2.set_xlabel('indentation δ'); ax2.set_ylabel('force F'); ax2.legend(fontsize=8)
    ax2.set_title('force against indentation')
    fig.tight_layout(); fig.savefig(stem + '_kelvin_hertz.png', dpi=130)
    print('wrote', stem + '_kelvin_hertz.png')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--kelvin':
        for stem in sys.argv[2:]:
            plot_kelvin(stem)
    else:
        plot_half_space(sys.argv[1:] or ['contact'])
