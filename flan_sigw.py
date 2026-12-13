import torch
import numpy as np
import scipy
#we disable auto-differentiation to reduce memory usage
torch.set_grad_enabled(False)
 
 
def build_log_normal(A_star, k_star, sigma_star):
    def Delta_zeta(k):
        if torch.is_tensor(k):
            denom = np.sqrt(2. * np.pi * sigma_star**2)
            return A_star * torch.exp(-torch.log(k/k_star)**2 / (2. * sigma_star**2)) / denom
        else:
            return A_star * np.exp(-np.log(k/k_star)**2 / (2. *sigma_star**2)) / np.sqrt(2. * np.pi * sigma_star**2)
    return Delta_zeta
 
def T_rad(q, s):
    return 12.*(q**2 -1)**2*(s**2 - 1)**2*(q**2 + s**2 - 6)**4/(s**2 - q**2)**8*((np.log((3 - q**2)/np.fabs(3 - s**2)) + 2*(s**2 - q**2)/(q**2 + s**2 - 6))**2 + np.pi**2*np.heaviside(s - np.sqrt(3), 0.5))
 
def Omega_gw_semianalitic(k, Delta_zeta):
    q = np.arange(0., 0.999, 0.01)
    s  = 10**np.arange(0, 3, 0.005)
    y = T_rad(q[:, None, None], s[None, :, None])*Delta_zeta(0.5*k[None, None, :]*(q[:, None, None] + s[None, :, None]))*Delta_zeta(0.5*k[None, None, :]*(s[None, :, None]-q[:, None, None]))
    return scipy.integrate.trapezoid(scipy.integrate.trapezoid(y, s, axis = 1), q, axis = 0)
 
def jackknife_mean_std(X):
    M = len(X)
 
    theta_i = (torch.sum(X) - X) / (M - 1)
 
    mean = torch.mean(theta_i)
    std_jackknife = torch.sqrt(torch.mean((M - 1) * (mean - theta_i)**2))
 
    return mean, std_jackknife
 
def generate_gaussian_field_x(N, L, Delta_X, device=torch.device('cpu')):
    dx3 = (L/N)**3
    P_X = lambda k: Delta_X(k)*2.*np.pi**2/k**3
    q_whole = 2*torch.pi*torch.fft.fftfreq(N, d=L/N, device=device)
    q_half  = 2*torch.pi*torch.fft.rfftfreq(N, d=L/N, device=device)
    qx, qy, qz = torch.meshgrid(q_whole, q_whole, q_half, indexing='ij')
    q_grid = torch.sqrt(qx**2 + qy**2 + qz**2)
 
    X_wn = (N / L)**1.5 * torch.randn((N, N, N), device=device, dtype=torch.float32)
    X_k = torch.fft.rfftn(X_wn, s=(N, N, N), dim=(0, 1, 2))*dx3
    X_k[q_grid > 0] = X_k[q_grid > 0] * torch.sqrt(P_X(q_grid[q_grid > 0]))
    X_k[q_grid == 0] = 0
 
    return torch.fft.irfftn(X_k, s=(N, N, N), dim=(0, 1, 2))/dx3
 
def generate_gaussian_field_k(N, L, Delta_X, device=torch.device('cpu')):
    dx3 = (L/N)**3
    P_X = lambda k: Delta_X(k)*2.*np.pi**2/k**3
    q_whole = 2*torch.pi*torch.fft.fftfreq(N, d=L/N, device=device)
    q_half  = 2*torch.pi*torch.fft.rfftfreq(N, d=L/N, device=device)
    qx, qy, qz = torch.meshgrid(q_whole, q_whole, q_half, indexing='ij')
    q_grid = torch.sqrt(qx**2 + qy**2 + qz**2)
 
    X_wn = (N / L)**1.5 * torch.randn((N, N, N), device=device, dtype=torch.float32)
    if device.type == 'xpu':
        torch.xpu.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
 
    X_k = torch.fft.rfftn(X_wn, s=(N, N, N), dim=(0, 1, 2))*dx3
    X_k[q_grid > 0] = X_k[q_grid > 0] * torch.sqrt(P_X(q_grid[q_grid > 0]))
    X_k[q_grid == 0] = 0
 
    return X_k
 
def generate_nongaussian_field_k(N, L, Delta_X_gauss, F_NL, G_NL, device = torch.device('cpu'), remove_zero_mode = True):
    X_gauss = generate_gaussian_field_x(N, L, Delta_X_gauss, device = device)
    X = X_gauss + F_NL*(X_gauss**2) + G_NL*X_gauss**3
    dx3 = (L/N)**3
    if remove_zero_mode: 
        X -= torch.mean(X)
    X_k = torch.fft.rfftn(X, s=(N, N, N), dim=(0, 1, 2))*dx3
    return X_k
 
 
def compute_laplacian_x(N, L, X, device = torch.device('cpu')):
    q_whole = 2*torch.pi*torch.fft.fftfreq(N, d=L/N, device=device)
    q_half  = 2*torch.pi*torch.fft.rfftfreq(N, d=L/N, device=device)
    qx, qy, qz = torch.meshgrid(q_whole, q_whole, q_half, indexing='ij')
    q_grid = torch.sqrt(qx**2 + qy**2 + qz**2)
    #since we transform and immediately transform back we can avoid to normalize by dx^3
    X_k = torch.fft.rfftn(X, s=(N, N, N), dim=(0, 1, 2))
    return torch.fft.irfftn( - q_grid**2*X_k, s=(N, N, N), dim=(0, 1, 2)).real
 
def generate_nongaussian_nonlocal_field_k(N, L, Delta_X_gauss, k_star, alpha_NL, beta_NL, device = torch.device('cpu'), remove_zero_mode = True):
    X_gauss = generate_gaussian_field_x(N, L, Delta_X_gauss, device = device)
    X = X_gauss + (alpha_NL/k_star**2)*compute_laplacian_x(N, L, X_gauss**2, device = device)
    X += (beta_NL/k_star**2)*X_gauss*compute_laplacian_x(N, L, X_gauss, device = device)
    if remove_zero_mode: 
        X -= torch.mean(X)
    dx3 = (L/N)**3
    X_k = torch.fft.rfftn(X, s=(N, N, N), dim=(0, 1, 2))*dx3
    return X_k
 
 
 
def generate_nongaussian_field_log_k(N, L, Delta_X_gauss, mu, device = torch.device('cpu')):
    X_gauss = generate_gaussian_field_x(N, L, Delta_X_gauss, device = device)
    X = -mu*torch.log(torch.abs(1. - X_gauss/mu))
    dx3 = (L/N)**3
    X_k = torch.fft.rfftn(X, s=(N, N, N), dim=(0, 1, 2))*dx3
    return X_k
 
#estimates the errors with Jackknife method
def compute_power_spectrum_k(k, X_k, L, Delta=1, n_blocks_1d=4):
    device = X_k.device
    N = len(X_k[:, 0, 0])
 
    k_min = 2. * torch.pi / L
    kx = torch.fft.fftfreq(N, d=L/N, device=device) * 2 * torch.pi
    kz_r = torch.fft.rfftfreq(N, d=L/N, device=device) * 2 * torch.pi
    kx_grid, ky_grid, kz_grid = torch.meshgrid(kx, kx, kz_r, indexing='ij')
    k_grid = torch.sqrt(kx_grid**2 + ky_grid**2 + kz_grid**2)
 
    delta_k = Delta * k_min
    mask = (k_grid < k + delta_k/2.) & (k_grid > k - delta_k/2.)
 
    P_bins_full = torch.abs(X_k[mask]).flatten()**2 / L**3
    P_central = torch.mean(P_bins_full)
    return P_central.cpu().numpy()
 
def I_c(u, v, eps=0.):
    res = (u**2 + v**2 - 3)*(-4.*u*v + (u**2 + v**2 - 3)*torch.log(torch.abs(((3 - (u + v)**2)**2 + eps**2)**0.5/(3 - (u - v)**2))))
    return (27.0 / 32.0) * res / (u**3 * v**3)
 
def I_s(u, v, eps=0.):
    res = np.pi*(u**2 + v**2 - 3)**2 * torch.heaviside(u + v - 3**0.5, torch.tensor(0., device=u.device))
    return (27.0 / 32.0) * res / (u**3 * v**3)
 
#given the number of lattice spacings per side, and the side length, computed the polarization tensors
#threshold is a number in (0.5, 1) which can be chosen in the definition of the basis.
#in practice, if \hat k has a y component smaller than threshold, then u_hat = e_y\cross k_hat;
#if larger, u_hat = e_x \cross k_hat. In fact, for k_hat = e_y, u_hat = 0, nonsensical.
#I choose a variable threshold to check that the final result doesn't depend on its value.
#notice that because of hairy ball theorem, there is not a continuous way to map hat k to hat u!
 
def compute_polarization_basis(N, L, device, threshold=0.5):
    k_whole = 2*torch.pi*torch.fft.fftfreq(N, d=L/N, device=device)
    k_half = 2*torch.pi*torch.fft.rfftfreq(N, d=L/N, device=device)
    kx, ky, kz = torch.meshgrid(k_whole, k_whole, k_half, indexing='ij')
    k_vec = torch.stack([kx, ky, kz], dim=0)
    k_grid = torch.sqrt(torch.sum(k_vec**2, dim=0))
    k_hat = torch.zeros_like(k_vec, device=device)
 
    k_mask = k_grid > 0
    k_hat[:, k_mask] = k_vec[:, k_mask] / k_grid[k_mask]
    e_x = torch.tensor([1., 0., 0.], device=device).view(3, 1, 1, 1)
    e_y = torch.tensor([0., 1., 0.], device=device).view(3, 1, 1, 1)
 
    u_hat = torch.zeros_like(k_hat, device=device)
    y_mask = torch.abs(k_hat[1]) < threshold
    u_hat[:, y_mask] = torch.linalg.cross(e_y.expand_as(k_hat)[:, y_mask], k_hat[:, y_mask], dim=0)
    u_hat[:, ~y_mask] = torch.linalg.cross(e_x.expand_as(k_hat)[:, ~y_mask], k_hat[:, ~y_mask], dim=0)
 
    u_mag = torch.norm(u_hat, dim=0, keepdim=True)
    u_mask = u_mag > 0
    u_hat = torch.where(u_mask, u_hat / u_mag, torch.zeros_like(u_hat))
    v_hat = torch.linalg.cross(k_hat, u_hat, dim=0)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
 
    e_plus = inv_sqrt2 * (u_hat[:, None, ...] * u_hat[None, :, ...] -
                          v_hat[:, None, ...] * v_hat[None, :, ...])
 
    e_cross = inv_sqrt2 * (u_hat[:, None, ...] * v_hat[None, :, ...] +
                           v_hat[:, None, ...] * u_hat[None, :, ...])
    return k_grid, e_plus, e_cross
 
def create_smooth_density_grid(u_min=1e-2, u_max=15.0, N_modes=150, u_pivot=1, sigma=1, amplitude=10.0, device=torch.device('cpu')):
    u_dense = np.linspace(u_min, u_max, 5000)
    rho = 1.0 + amplitude * np.exp(-0.5 * ((u_dense - u_pivot) / sigma)**2)
    n_cum = scipy.integrate.cumulative_trapezoid(rho, u_dense, initial=0)
 
    n_cum_normalized = n_cum / n_cum[-1] * (N_modes - 1)
    n_integer_indices = np.arange(N_modes)
    u_grid = np.interp(n_integer_indices, n_cum_normalized, u_dense)
    u_tensor = torch.tensor(u_grid, dtype=torch.float32, device=device)
 
    w = torch.zeros_like(u_tensor)
    w[1:-1] = (u_tensor[2:] - u_tensor[:-2]) / 2.0
    w[0] = (u_tensor[1] - u_tensor[0]) / 2.0
    w[-1] = (u_tensor[-1] - u_tensor[-2]) / 2.0
 
    return u_tensor, w
 
def build_indicator_evaluator(u_centers, w_widths, phi_amplitudes):
    device = u_centers.device
    N = len(u_centers)
 
    edges = torch.zeros(N + 1, dtype=u_centers.dtype, device=device)
    edges[1:-1] = (u_centers[1:] + u_centers[:-1]) / 2.0
    edges[0] = u_centers[0] - w_widths[0] / 2.0
    edges[-1] = u_centers[-1] + w_widths[-1] / 2.0
 
    #n: if given, only the first n modes are gathered
    def evaluate(x, n=None):
        mu_indices = torch.bucketize(x, edges) - 1
        mu_indices = torch.clamp(mu_indices, 0, N - 1)
        amplitudes = phi_amplitudes if n is None else phi_amplitudes[:, :n]
        return amplitudes[mu_indices]
 
    return evaluate
 
#takes as input the grid and associated weights
 
def decompose_kernels(u, w):
    U, V = torch.meshgrid(u, u, indexing='ij')
    mask = (torch.abs(U - V) <= 1) & (U + V >= 1)
    W_sqrt = torch.sqrt(w)
    W_mat = torch.outer(W_sqrt, W_sqrt)
    eps = 1e-5
 
    I_c_samples = torch.zeros_like(U)
    I_s_samples = torch.zeros_like(U)
    I_c_samples[mask] = I_c(U[mask], V[mask], eps)
    I_s_samples[mask] = I_s(U[mask], V[mask])
 
    #we need to weight according to the width of the intervals over which the deltas are discretized
    I_c_weighted = I_c_samples * W_mat
    I_s_weighted = I_s_samples * W_mat
 
    #notice that the result are normally sorted from smaller to larger considering their sign
    #we actually want them sorted in terms of their absolute value!
    sigma_c, phi_c = torch.linalg.eigh(I_c_weighted)
    abs_indices = torch.argsort(torch.abs(sigma_c), descending=True)
    sigma_c = sigma_c[abs_indices]
    phi_c_weighted = phi_c[:, abs_indices]
 
    sigma_s, phi_s_weighted = torch.linalg.eigh(I_s_weighted)
    abs_indices = torch.argsort(torch.abs(sigma_s), descending=True)
    sigma_s = sigma_s[abs_indices]
    phi_s_weighted = phi_s_weighted[:, abs_indices]
 
    phi_c_samples = phi_c_weighted / W_sqrt.unsqueeze(1)
    phi_s_samples = phi_s_weighted / W_sqrt.unsqueeze(1)
 
    phi_c = build_indicator_evaluator(u, w, phi_c_samples)
    phi_s = build_indicator_evaluator(u, w, phi_s_samples)
 
    return sigma_c, sigma_s, phi_c, phi_s
 
#legacy (unoptimized) path, kept for reference and testing
 
def compute_grad_V(k, Phi_q, L, u, N_alpha, phi_c, phi_s):
    device = Phi_q.device
    N = len(Phi_q[:, 0, 0])
    dx3 = (L / N)**3
    N_modes_s, N_modes_c = N_alpha
 
    #create the 3D grid
    q_whole = 2*torch.pi*torch.fft.fftfreq(N, d=L/N, device=device)
    q_half  = 2*torch.pi*torch.fft.rfftfreq(N, d=L/N, device=device)
    qx, qy, qz = torch.meshgrid(q_whole, q_whole, q_half, indexing='ij')
    q_grid = torch.sqrt(qx**2 + qy**2 + qz**2)
    arg = q_grid / k
 
    mask_q = (q_grid > 0) * (arg < torch.max(u)) * (arg >= torch.min(u))
    #move the mode index first: (N_modes, N, N, N//2+1), contiguous, so that each
    #3D FFT acts on a contiguous block and the modes are the (outer) batch dimension
    phi_s_eval = phi_s(arg)[..., :N_modes_s].permute(3, 0, 1, 2)
    phi_c_eval = phi_c(arg)[..., :N_modes_c].permute(3, 0, 1, 2)
 
    Phi_q_exp = Phi_q[None, ...]
    V_s_q = torch.where(mask_q[None, ...], phi_s_eval * Phi_q_exp, 0.0).contiguous()
    V_c_q = torch.where(mask_q[None, ...], phi_c_eval * Phi_q_exp, 0.0).contiguous()
 
    grad_s = torch.zeros((3, N_modes_s, N, N, N), dtype=torch.float32, device=device)
    grad_c = torch.zeros((3, N_modes_c, N, N, N), dtype=torch.float32, device=device)
 
    ik = [1j * qx[None, ...], 1j * qy[None, ...], 1j * qz[None, ...]]
 
    for i in range(3):
        mul_k_s = torch.mul(ik[i], V_s_q).contiguous()
        grad_s[i] = torch.fft.irfftn(mul_k_s, s=(N, N, N), dim=(1, 2, 3)).real / dx3
 
        mul_k_c = torch.mul(ik[i], V_c_q).contiguous()
        grad_c[i] = torch.fft.irfftn(mul_k_c, s=(N, N, N), dim=(1, 2, 3)).real / dx3
 
    return grad_s, grad_c
 
def compute_envelopes(k, Phi_q, L, u, N_alpha, sigma_c, sigma_s, phi_c, phi_s, threshold):
    device = Phi_q.device
    N = Phi_q.shape[0]
    dx3 = (L / N)**3
    #different because the coefficient of the sine needs less modes to be reconstructed
    N_modes_s, N_modes_c = N_alpha
 
    #prepare the polarization tensors
    k_grid, e_plus, e_cross = compute_polarization_basis(N, L, device, threshold)
 
    #compute the gradients of V_alpha_s, V_alpha_c
    #dimensions = (3, N_modes_alpha, N, N, N)
    grad_s, grad_c = compute_grad_V(k, Phi_q, L, u, N_alpha, phi_c, phi_s)
 
    sigma_s_reduced = sigma_s[:N_modes_s]
    sigma_c_reduced = sigma_c[:N_modes_c]
 
    #this is the tensor source in real space
    #sum over the reconstruction modes (alpha in the paper)
    #after this dimensions are (3, 3, N, N, N)
    tensor_source_A = torch.einsum('amxyz, bmxyz, m -> abxyz', grad_s, grad_s, sigma_s_reduced)
    tensor_source_B = torch.einsum('amxyz, bmxyz, m -> abxyz', grad_c, grad_c, sigma_c_reduced)
 
    tensor_source_A_k = torch.fft.rfftn(tensor_source_A, dim=(2, 3, 4)) * dx3
    tensor_source_B_k = torch.fft.rfftn(tensor_source_B, dim=(2, 3, 4)) * dx3
    del tensor_source_A, tensor_source_B
 
    A_plus = torch.einsum('abxyz, abxyz->xyz', e_plus, torch.real(tensor_source_A_k)) + 1j*torch.einsum('abxyz, abxyz->xyz', e_plus, torch.imag(tensor_source_A_k))
    B_plus = torch.einsum('abxyz, abxyz->xyz', e_plus, torch.real(tensor_source_B_k)) + 1j*torch.einsum('abxyz, abxyz->xyz', e_plus, torch.imag(tensor_source_B_k))
    A_cross = torch.einsum('abxyz, abxyz->xyz', e_cross, torch.real(tensor_source_A_k)) + 1j*torch.einsum('abxyz, abxyz->xyz', e_cross, torch.imag(tensor_source_A_k))
    B_cross = torch.einsum('abxyz, abxyz->xyz', e_cross, torch.real(tensor_source_B_k)) + 1j*torch.einsum('abxyz, abxyz->xyz', e_cross, torch.imag(tensor_source_B_k))
 
    return -4*k**(-2)*A_plus, 4*k**(-2)*B_plus, -4*k**(-2)*A_cross, 4*k**(-2)*B_cross
 
#N_alpha is the number of modes included in the reconstruction
#very important: Phi_q has to be normalized (not irfftn, but irfftn *dx3)

#--------------------------------------------------------------------------------------
# Optimized pipeline
#
# Everything that does not depend on the realization Phi_q (Fourier grids, shell,
# polarization tensors on the shell, kernel basis functions phi_alpha(q/k) masked to
# the reconstruction range) is computed once per (N, L, k, N_alpha) and cached.
# Per realization only the Phi_q-dependent work is done:
#   - 3 * N_alpha inverse FFTs per kernel (gradients of V_alpha),
#   - the 6 independent components of the symmetric source (instead of 9),
#   - 6 forward FFTs per kernel (instead of 9),
#   - the polarization contraction only on the modes of the shell |k| ~ k
#     (the only ones entering the power spectrum).
# The modes alpha can be processed in chunks (mode_chunk) to cap peak memory.
#--------------------------------------------------------------------------------------

#independent components of a symmetric 3x3 tensor and their multiplicity in e^{ij} S_ij
_SYM_COMPONENTS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
_SYM_WEIGHTS = [1., 1., 1., 2., 2., 2.]

def _fourier_grid(N, L, device):
    q_whole = 2*torch.pi*torch.fft.fftfreq(N, d=L/N, device=device)
    q_half  = 2*torch.pi*torch.fft.rfftfreq(N, d=L/N, device=device)
    qx, qy, qz = torch.meshgrid(q_whole, q_whole, q_half, indexing='ij')
    q_grid = torch.sqrt(qx**2 + qy**2 + qz**2)
    return qx, qy, qz, q_grid

def prepare_k(k, L, N, u, N_alpha, phi_c, phi_s, threshold=0.5, Delta=1, device=torch.device('cpu')):
    """Realization-independent quantities for a given (k, L, N, N_alpha)."""
    k = float(k)
    L = float(L)
    N_modes_s, N_modes_c = N_alpha
    qx, qy, qz, q_grid = _fourier_grid(N, L, device)

    #shell used for the power spectrum (same definition as compute_power_spectrum_k)
    delta_k = Delta * 2. * np.pi / L
    shell = (q_grid < k + delta_k/2.) & (q_grid > k - delta_k/2.)
    shell_idx = torch.nonzero(shell.flatten()).squeeze(1)

    #polarization tensors, only on the shell, packed as the 6 independent components
    #(off-diagonal ones multiplied by 2, since the source is symmetric)
    _, e_plus, e_cross = compute_polarization_basis(N, L, device, threshold)
    e_plus = e_plus.reshape(3, 3, -1)[:, :, shell_idx]
    e_cross = e_cross.reshape(3, 3, -1)[:, :, shell_idx]
    e6_plus = torch.stack([w_*e_plus[a, b] for (a, b), w_ in zip(_SYM_COMPONENTS, _SYM_WEIGHTS)])
    e6_cross = torch.stack([w_*e_cross[a, b] for (a, b), w_ in zip(_SYM_COMPONENTS, _SYM_WEIGHTS)])
    del e_plus, e_cross

    #basis functions phi_alpha(q/k), restricted to the reconstruction range;
    #mode index first so that every 3D FFT acts on a contiguous block
    arg = q_grid / k
    mask_q = (q_grid > 0) & (arg < torch.max(u)) & (arg >= torch.min(u))
    def masked_basis(phi, n):
        out = phi(arg, n).permute(3, 0, 1, 2)
        return torch.where(mask_q[None], out, 0.).contiguous()
    W_s = masked_basis(phi_s, N_modes_s)
    W_c = masked_basis(phi_c, N_modes_c)

    return dict(k=k, L=L, N=N, q=(qx, qy, qz), shell_idx=shell_idx,
                e6_plus=e6_plus, e6_cross=e6_cross, W_s=W_s, W_c=W_c)

def _source_on_shell(ctx, Phi_q, W, sigma, mode_chunk=None, contraction='auto'):
    """
    Phi_q: batch of R realizations, shape (R, N, N, N//2+1).
    Returns the 6 independent components of [sum_alpha sigma_alpha d_i V_alpha d_j V_alpha]_k
    evaluated on the shell modes only; shape (R, 6, N_shell).
    contraction: 'loop' (in-place multiply-add per mode: fastest on CPU, but ~6 N_alpha kernel
    launches), 'sum' (a few large kernels: better on GPUs at small N), 'auto' (loop on CPU, sum otherwise).
    """
    N, L = ctx['N'], ctx['L']
    dx3 = (L / N)**3
    qx, qy, qz = ctx['q']
    R = Phi_q.shape[0]
    device = Phi_q.device
    n_modes = W.shape[0]
    chunk = n_modes if mode_chunk is None else mode_chunk
    if contraction == 'auto':
        contraction = 'loop' if device.type == 'cpu' else 'sum'
    #the gradients are left unnormalized (no 1/dx3); the factor 1/dx3^2 is folded into sigma
    sigma_scaled = (sigma / dx3**2).to(device=device, dtype=torch.float32)
    if contraction == 'loop':
        #moved to the host once, to avoid a device synchronization per mode
        sigma_host = sigma_scaled.cpu().double().tolist()

    source = torch.zeros((R, 6, N, N, N), dtype=torch.float32, device=device)
    g = torch.empty((3, R, chunk, N, N, N), dtype=torch.float32, device=device)
    for m0 in range(0, n_modes, chunk):
        m1 = min(m0 + chunk, n_modes)
        n = m1 - m0
        V_q = W[None, m0:m1] * Phi_q[:, None]
        #gradients in real space, written into the preallocated buffer, shape (3, R, n, N, N, N)
        for i, q_i in enumerate((qx, qy, qz)):
            torch.fft.irfftn(1j*q_i*V_q, s=(N, N, N), dim=(2, 3, 4), out=g[i, :, :n])
        del V_q
        gc = g[:, :, :n]
        if contraction == 'loop':
            #in-place multiply-add per mode; much faster than einsum, which turns the mode sum
            #into N^3 tiny matrix products
            for j in range(n):
                s = sigma_host[m0 + j]
                for c, (a, b) in enumerate(_SYM_COMPONENTS):
                    source[:, c].addcmul_(gc[a, :, j], gc[b, :, j], value=s)
        else:
            sg = gc * sigma_scaled[m0:m1].view(1, 1, n, 1, 1, 1)
            for c, (a, b) in enumerate(_SYM_COMPONENTS):
                source[:, c] += torch.sum(gc[a] * sg[b], dim=1)
            del sg
        del gc
    del g

    source_k = torch.fft.rfftn(source, dim=(2, 3, 4)) * dx3
    del source
    return source_k.reshape(R, 6, -1)[:, :, ctx['shell_idx']]

def compute_shell_power(ctx, Phi_q, sigma_c, sigma_s, mode_chunk=None, contraction='auto'):
    """
    Power spectra of A_+, B_+, A_x, B_x at k (shell average) for a batch of R realizations
    Phi_q of shape (R, N, N, N//2+1); returns a tensor of shape (4, R).
    """
    k, L = ctx['k'], ctx['L']
    n_s = ctx['W_s'].shape[0]
    n_c = ctx['W_c'].shape[0]
    S_A = _source_on_shell(ctx, Phi_q, ctx['W_s'], sigma_s[:n_s], mode_chunk, contraction)
    S_B = _source_on_shell(ctx, Phi_q, ctx['W_c'], sigma_c[:n_c], mode_chunk, contraction)

    e6p = ctx['e6_plus'].to(S_A.dtype)[None]
    e6x = ctx['e6_cross'].to(S_A.dtype)[None]
    #the prefactors -4/k^2 and 4/k^2 enter squared
    norm = (4. / k**2)**2 / L**3
    P = torch.stack([
        torch.mean(torch.abs(torch.sum(e6p*S_A, dim=1))**2, dim=-1),
        torch.mean(torch.abs(torch.sum(e6p*S_B, dim=1))**2, dim=-1),
        torch.mean(torch.abs(torch.sum(e6x*S_A, dim=1))**2, dim=-1),
        torch.mean(torch.abs(torch.sum(e6x*S_B, dim=1))**2, dim=-1),
    ]) * norm
    return P

#function factory that given the discretization u, the weights w, builds everything
#mode_chunk: number of modes alpha processed at once (None = all); lower it to save memory
#            (peak memory grows with R * mode_chunk * N^3)
#cache_size: number of (k, L, N, N_alpha) geometries kept in memory; each holds two
#            (N_alpha, N, N, N//2+1) tables, so keep it small on GPUs with little memory
#contraction: 'auto', 'loop' or 'sum', see _source_on_shell
#
#the returned function Omega_gw(k, Phi_q, L, N_alpha) accepts either a single field
#Phi_q of shape (N, N, N//2+1), returning a 0-d tensor, or a batch of R realizations of
#shape (R, N, N, N//2+1) (all with the same k and L), returning a tensor of shape (R,)

def build_Omega_gw(u, w, threshold=0.5, Delta=1, mode_chunk=None, cache_size=2, contraction='auto'):
    sigma_c, sigma_s, phi_c, phi_s = decompose_kernels(u, w)
    cache = {}

    def get_ctx(k, L, N, N_alpha, device):
        key = (float(k), float(L), N, tuple(N_alpha), str(device))
        if key not in cache:
            if len(cache) >= cache_size:
                cache.pop(next(iter(cache)))
            cache[key] = prepare_k(k, L, N, u, N_alpha, phi_c, phi_s, threshold, Delta, device)
        return cache[key]

    def compute_Omega_gw_eval(k, Phi_q, L, N_alpha):
        single = Phi_q.dim() == 3
        if single:
            Phi_q = Phi_q[None]
        N = Phi_q.shape[1]
        ctx = get_ctx(k, L, N, N_alpha, Phi_q.device)
        P = compute_shell_power(ctx, Phi_q, sigma_c, sigma_s, mode_chunk, contraction)
        omega = ctx['k']**3 * torch.sum(P, dim=0) / (48. * np.pi**2)
        omega = omega.cpu()
        return omega[0] if single else omega

    compute_Omega_gw_eval.cache = cache
    return compute_Omega_gw_eval