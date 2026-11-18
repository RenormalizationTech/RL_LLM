"""Reserved production dataset RNG identity; no generation occurs here."""

SEALED_POOL_SEED = 20261122
SEALED_POOL_SALT = "t6-stage-b-sealed-v1"


def reject_software_seed(seed: int) -> None:
    if seed == SEALED_POOL_SEED:
        raise ValueError("Seed is reserved for sealed production data")
