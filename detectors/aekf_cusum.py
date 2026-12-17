"""STUB (owner: R3). 7-state body-frame AEKF [p,q,r,g1..g4] + one-sided CUSUM per motor on e_i = 1 - gamma_hat_i.
info['gamma_hat'] must be filled (array of 4). Register tuned (Q, R, nu, h) in configs/aekf_cusum.yaml."""


class AEKFCUSUM:
    name = "aekf_cusum"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("R3: implement detectors/aekf_cusum.py")
