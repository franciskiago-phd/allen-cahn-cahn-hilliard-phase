import numpy as np


def free_energy(phi: np.ndarray, eps: float, L: float) -> float:
    N = phi.shape[0]
    dx = L / N
    k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    phi_hat = np.fft.fft2(phi)
    gx = np.fft.ifft2(1j * KX * phi_hat).real
    gy = np.fft.ifft2(1j * KY * phi_hat).real
    bulk = 0.25 * (phi ** 2 - 1.0) ** 2
    grad = 0.5 * (eps ** 2) * (gx ** 2 + gy ** 2)
    return float(np.sum(bulk + grad) * dx * dx)


def solve_cahn_hilliard_2d(N: int = 64, L: float = 2.0 * np.pi, eps: float = 0.12, dt: float = 1e-3, steps: int = 200, seed: int = 5):
    rng = np.random.default_rng(seed)
    phi = 0.05 * rng.standard_normal((N, N))
    dx = L / N
    k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY
    K4 = K2 * K2

    S = 2.0  # Stabilization constant
    denom = 1.0 + dt * (eps ** 2) * K4 + dt * S * K2
    energies = [free_energy(phi, eps, L)]
    mass0 = float(np.mean(phi))

    for _ in range(steps):
        f_nl = phi ** 3 - phi - S * phi
        rhs_hat = np.fft.fft2(phi) - dt * K2 * np.fft.fft2(f_nl)
        phi = np.fft.ifft2(rhs_hat / denom).real
        energies.append(free_energy(phi, eps, L))

    return phi, energies, mass0
