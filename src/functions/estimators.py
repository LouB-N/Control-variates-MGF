import numpy as np


def EMGF(T, u):
    """
    Estimates the MGF from samples T, with parameter u,
    using a common shift to avoid overflow.

    Parameters
    ----------
    T : numpy array
        Array of samples.
    u : float
        Parameter.
    """
    M = np.max(T) if u >= 0 else np.min(T) # to avoid overflow
    EMGF = np.exp(u * M) * np.mean(np.exp(u * (T - M)))
    return EMGF


def EMGF_CV(T, S, mgf_S, u, T_CV=None, S_CV=None, alpha=None):
    """
    Estimates the MGF with Control Variates from target samples T, source samples S,
    and with parameter u, using a common shift to avoid overflow.

    Parameters
    ----------
    T, S : numpy arrays
        Arrays of n coupled target and source samples.
    mgf_S : float
        MGF of S at u.
    u : float
        Parameter.
    T, S : numpy arrays, optional.
        Arrays of N coupled target and source samples to compute the CV coefficient.
        (independant from the n coupled samples to estimate the MGF)
    alpha: float, optional
        Control Variates coefficient, if not provided the default is the one minimizing the approximated variance.
    """
    X_all = np.concatenate([T, S])
    M = np.max(X_all) if u >= 0 else np.min(X_all) # to avoid overflow
    T_tilde = np.exp(u * (T - M))
    S_tilde = np.exp(u * (S - M))
    mean_S_tilde = np.exp(-u * M) * mgf_S
    if alpha is None: # alpha is unchanged by the shift, because the same shift is applied to T_tilde and S_tilde
        if T_CV is not None and S_CV is not None:
            T_tilde_CV = np.exp(u * (T_CV - M))
            S_tilde_CV = np.exp(u * (S_CV - M))
        else:
            T_tilde_CV = np.exp(u * (T - M))
            S_tilde_CV = np.exp(u * (S - M))
        alpha = np.cov(T_tilde_CV, S_tilde_CV)[0, 1] / np.var(S_tilde_CV, ddof=1)
    return np.exp(u * M) * (np.mean(T_tilde) + alpha*(mean_S_tilde - np.mean(S_tilde)))


def EMGF_ACV(T, S, S_nm, u, T_CV=None, S_CV=None, alpha=None):
    """
    Estimates the MGF with Approximate Control Variates from target samples T, source samples S,
    and with parameter u, using a common shift to avoid overflow.

    Parameters
    ----------
    T, S : numpy arrays
        Arrays of n coupled target and source samples.
    S_nm : numpy array
        Array of all n+m source samples.
    u : float
        Parameter.
    T, S : numpy arrays, optional.
        Arrays of N coupled target and source samples to compute the CV coefficient.
        (independant from the n coupled samples to estimate the MGF)
    alpha: float, optional
        Control Variates coefficient, if not provided the default is the one minimizing the approximated variance.
    """
    X_all = np.concatenate([T, S, S_nm])
    M = np.max(X_all) if u >= 0 else np.min(X_all) # to avoid overflow
    T_tilde = np.exp(u * (T - M))
    S_tilde = np.exp(u * (S - M))
    S_tilde_nm = np.exp(u * (S_nm - M))
    if alpha is None: # alpha is unchanged by the shift, because the same shift is applied to T_tilde and S_tilde
        if T_CV is not None and S_CV is not None:
            T_tilde_CV = np.exp(u * (T_CV - M))
            S_tilde_CV = np.exp(u * (S_CV - M))
        else:
            T_tilde_CV = np.exp(u * (T - M))
            S_tilde_CV = np.exp(u * (S - M))
        alpha = np.cov(T_tilde_CV, S_tilde_CV)[0, 1] / np.var(S_tilde_CV, ddof=1)
    return np.exp(u * M) * (np.mean(T_tilde) + alpha*(np.mean(S_tilde_nm) - np.mean(S_tilde)))