"""Figures for task outputs (PNG). matplotlib is imported only when a plot is made."""

from __future__ import annotations

from typing import Optional

HARTREE_TO_MHA = 1000.0


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_vqe_convergence(result, path: str, title: Optional[str] = None) -> str:
    """Energy of every evaluation, with Hartree-Fock and the exact energy for reference."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    steps = list(range(1, len(result.energies) + 1))
    if any(result.std_errors):
        ax.errorbar(steps, result.energies, yerr=result.std_errors, fmt="o-", ms=3, lw=1, capsize=2, label="VQE")
    else:
        ax.plot(steps, result.energies, "o-", ms=3, lw=1, label="VQE")
    ax.axhline(result.hf_energy, color="tab:gray", ls="--", lw=1, label="Hartree-Fock")
    ax.axhline(result.exact_energy, color="tab:green", ls=":", lw=1.5, label="Exact (active space)")
    ax.set_xlabel("Energy evaluation")
    ax.set_ylabel("Energy (Ha)")
    ax.set_title(title or f"VQE convergence ({result.optimizer}, {result.n_qubits} qubits)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pes(result, path: str, title: Optional[str] = None) -> str:
    """Potential energy curve: Hartree-Fock, exact (active space) and VQE per distance."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    points = result.points
    r = [p.distance for p in points]
    ax.plot(r, [p.hf_energy for p in points], "s--", ms=4, lw=1, color="tab:gray", label="Hartree-Fock")
    ax.plot(r, [p.exact_energy for p in points], "-", lw=1.5, color="tab:green", label="Exact (active space)")
    vqe = [(p.distance, p.vqe_energy, p.vqe_std_error or 0.0) for p in points if p.vqe_energy is not None]
    if vqe:
        ax.errorbar([v[0] for v in vqe], [v[1] for v in vqe], yerr=[v[2] for v in vqe],
                    fmt="o", ms=5, capsize=3, color="tab:blue", label="VQE")
    ax.set_xlabel("Distance (Å)")
    ax.set_ylabel("Energy (Ha)")
    ax.set_title(title or "Potential energy scan")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


_SPIN_COLOURS = {"singlet": "tab:blue", "triplet": "tab:red", "quintet": "tab:purple"}


def plot_vqd_levels(result, path: str, title: Optional[str] = None) -> str:
    """Energy levels: VQD (left) and exact (right), coloured by spin, excitation energies in eV."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=130)
    ground = result.exact_energies[0]
    columns = (("VQD", 0.0, [(s.energy, s.spin) for s in result.states if s.energy is not None]),
               ("Exact", 1.0, list(zip(result.exact_energies, result.exact_spins, strict=True))))
    for _, x, levels in columns:
        for energy, spin in levels:
            ev = (energy - ground) * 27.211386245988
            ax.hlines(ev, x - 0.3, x + 0.3, color=_SPIN_COLOURS.get(spin, "tab:gray"), lw=2.5)
            ax.annotate(f"{ev:.2f}", (x + 0.32, ev), va="center", fontsize=7)
    for spin, colour in _SPIN_COLOURS.items():
        ax.plot([], [], color=colour, lw=2.5, label=spin)
    ax.set_xticks([column[1] for column in columns], [column[0] for column in columns])
    ax.set_xlim(-0.6, 1.7)
    ax.set_ylabel("Energy above the exact ground state (eV)")
    ax.set_title(title or f"Lowest {result.n_states_requested} states ({result.n_qubits} qubits)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
