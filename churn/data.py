"""Generación de una cohorte ficticia de clientes de telecomunicaciones.

Las variables son observables en t0. La etiqueta es una realización aleatoria
posterior de abandono durante 30 días, nunca parte de las variables predictoras.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .schema import FEATURES, TARGET

SEED = 2027
N_CUSTOMERS = 6000


def generate(n: int = N_CUSTOMERS, seed: int = SEED) -> pd.DataFrame:
    if n < 100:
        raise ValueError('Se requieren al menos 100 clientes simulados.')
    rng = np.random.default_rng(seed)
    service = rng.choice(['fiber', 'cable', 'wireless'], n, p=[.55, .30, .15])
    contract = rng.choice(['monthly', 'annual', 'biennial'], n, p=[.48, .34, .18])
    tenure = np.round(np.clip(rng.gamma(2.3, 13, n) + 8*(contract == 'biennial'), 1, 84)).astype(int)
    fee = np.round(np.clip(rng.normal(105, 23, n) + 24*(service == 'fiber') - 17*(service == 'wireless'), 20, 250), 2)
    outage = np.round(np.clip(rng.gamma(1.6, 4.6, n) + rng.gamma(1.3, 5.5, n)*(service == 'wireless'), 0, 120), 1)
    support = np.minimum(rng.poisson(.50 + outage/12, n), 12)
    autopay = np.where(rng.random(n) < .45 + .24*(contract != 'monthly'), 'yes', 'no')
    late = np.minimum(rng.poisson(np.where(autopay == 'yes', .35, .90), n), 6)
    usage = np.round(np.clip(rng.normal(0, 18, n) - 0.65*outage - 1.5*support, -80, 80), 1)
    # Factores no observados y no linealidad para evitar una separación artificial perfecta.
    latent = rng.normal(0, .85, n)
    score = (-2.75 - .035*(tenure-20) + .013*(fee-100) + .29*support + .42*late
             + .042*outage - .026*usage + .62*(contract == 'monthly') - .55*(contract == 'biennial')
             + .38*(autopay == 'no') + .25*(service == 'wireless')
             + .35*((support >= 3) & (outage >= 10)) + latent)
    prob = 1 / (1 + np.exp(-score))
    target = rng.binomial(1, prob)
    return pd.DataFrame({'tenure_months': tenure, 'monthly_fee': fee, 'support_tickets': support,
                         'late_payments': late, 'outage_hours': outage, 'usage_change': usage,
                         'contract': contract, 'autopay': autopay, 'service': service,
                         TARGET: target}, columns=FEATURES + [TARGET])
