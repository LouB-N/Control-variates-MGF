import argparse
import random
from tqdm import tqdm
import numpy as np
import openturns as ot
from src.functions.create_samples import create_samples
from src.functions.estimators import EMGF, EMGF_ACV
from src.functions.plots import plot_var_ratio
from scipy.integrate import quad, dblquad
from scipy.special import gamma, gammainc

parser = argparse.ArgumentParser(description="Variance ratio of the ACV and standard MGF estimators.")
parser.add_argument("--n_list", type=int, nargs="+", default=[1_000, 10_000])
parser.add_argument("--n_exp", type=int, default=1000)
parser.add_argument("--n_u", type=int, default=50)
parser.add_argument("--u_min", type=float, default=1)
parser.add_argument("--u_max", type=int, default=120)
parser.add_argument("--param_copula", type=float, default=3)
parser.add_argument("--EVI", type=float, default=-0.5)
parser.add_argument("--EVI_diff", type=float, default=1)
parser.add_argument("--endpoint", type=float, default=1)
parser.add_argument("--m_ratio", type=int, default=2)
parser.add_argument("--N_prop", type=int, default=10)
args = parser.parse_args()

scenarios = {"equal": (args.EVI, args.EVI), "diff": (args.EVI - args.EVI_diff, args.EVI)} # (EVI_T, EVI_S)


def u_bound(N, evi_t, evi_s):
    # value of u where growth condition (7) equals 1, with L(u) = endpoint**(1/EVI) for GPD marginals
    return min(N**(-evi_s), N**(2 / (-1/evi_s - 1/evi_t))) / args.endpoint

def mgf_neg(a, k, endpoint):
    c = a * endpoint
    return gamma(k + 1) * c**(-k) * gammainc(k, c)

def surv_copula(p, q, theta):
    s = ((-np.log1p(-p))**theta + (-np.log1p(-q))**theta)**(1 / theta)
    return p + q + np.expm1(-s)

def corr_factor(u_list, m_ratio, evi_t, evi_s, theta, endpoint):
    k_t, k_s = -1 / evi_t, -1 / evi_s
    def corr(u):
        p = lambda t: (t / (u * endpoint))**k_t
        q = lambda s: (s / (u * endpoint))**k_s
        f = lambda s, t: np.exp(-t - s) * (surv_copula(p(t), q(s), theta) - p(t) * q(s))
        cov = dblquad(f, 0, u * endpoint, 0, u * endpoint, epsabs=0, epsrel=1e-6)[0]
        var_t = mgf_neg(2 * u, k_t, endpoint) - mgf_neg(u, k_t, endpoint)**2
        var_s = mgf_neg(2 * u, k_s, endpoint) - mgf_neg(u, k_s, endpoint)**2
        return cov / np.sqrt(var_t * var_s)
    return 1 - (m_ratio / (1 + m_ratio)) * np.array([corr(u) for u in u_list])**2

def theorem1_limit(m_ratio, evi, theta):
    k, c = -1 / evi, 1 # c = 1 (same marginals)
    g = lambda s: (s**(k * theta) + (1 - s)**(k * theta))**(1 / theta - 2) * (s * (1 - s))**(k * theta - 1)
    v_B = k * (theta - 1) * quad(g, 0, 1, points=[0.5])[0]
    return 1 - (m_ratio / (1 + m_ratio)) * v_B**2 / (4**(1 / evi) * c)



ratios, u_lists, bounds, theory = {}, {}, {}, {}
factor = 1 + 1 / args.N_prop  # n_tot / n
N_dict = {n: int(n / args.N_prop) for n in args.n_list}
ratios, u_lists, bounds, theory = {}, {}, {}, {}
for name, (evi_t, evi_s) in scenarios.items():
    bounds[name] = {n: u_bound(N_dict[n], evi_t, evi_s) for n in args.n_list}
    u_lists[name] = np.geomspace(args.u_min, args.u_max, args.n_u)
    ratios[name] = {}
    theory[name] = factor * corr_factor(u_lists[name], args.m_ratio, evi_t, evi_s, args.param_copula, args.endpoint)
    for n in args.n_list:
        N, m = int(n/args.N_prop), args.m_ratio * n
        mgf, acv = np.zeros((args.n_u, args.n_exp)), np.zeros((args.n_u, args.n_exp))

        for i in tqdm(range(args.n_exp), desc=f"{name}, n={n}"):
            random.seed(i); ot.RandomGenerator.SetSeed(i); np.random.seed(i) # set random seeds
            T, S = create_samples(N + n + m, args.param_copula, -evi_t * args.endpoint, evi_t, -evi_s * args.endpoint, evi_s)
            T, S = T - args.endpoint, S - args.endpoint # same shift for all replications, avoids overflow
            T_N, S_N = T[:N], S[:N] # independent sample for the coefficient
            T_n, S_n, S_nm = T[N:N + n], S[N:N + n], S[N:]

            for k, u in enumerate(u_lists[name]):
                mgf[k, i] = EMGF(T[:N+n], u)
                acv[k, i] = EMGF_ACV(T_n, S_n, S_nm, u, T_CV=T_N, S_CV=S_N)

        ratios[name][n] = np.var(acv, axis=1, ddof=1) / np.var(mgf, axis=1, ddof=1)

asymp_limits = {"equal": factor * theorem1_limit(args.m_ratio, args.EVI, args.param_copula), "diff": factor}

plot_var_ratio(ratios, theory, u_lists, bounds, scenarios, N_dict, asymp_limits=asymp_limits,
               filename=f"var_ratio_n={args.n_list}_N=n_div_{args.N_prop}_n_exp={args.n_exp}_param_copula={args.param_copula}_EVI={args.EVI}_EVI_diff={args.EVI_diff}")