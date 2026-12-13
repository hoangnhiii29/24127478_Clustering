"""Controlled, independently seeded synthetic data for the EXP05 ablations.

Labels, roles and masks are evaluation metadata only. ``X`` is the sole input
to clustering. All geometries are two-dimensional and receive no feature-wise
normalization, which would change the prescribed density contrasts.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.special import ndtr
from sklearn.datasets import make_moons


@dataclass
class AblationDataset:
    """Observations plus evaluation-only labels, masks and generation facts."""

    X: np.ndarray
    y: np.ndarray
    evaluation_mask: np.ndarray
    roles: np.ndarray
    metadata: dict
    n_clusters: int = 2


def dataset_digest(data):
    """Hash features and evaluation assets with shape/dtype delimiters."""
    digest = hashlib.sha256()
    for array in (data.X, data.y, data.evaluation_mask, data.roles):
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def generate_dataset(family, seed, n_per_cluster=200, density_ratio=1.,
                     bridge_ratio=0., noise_ratio=0., **kwargs):
    """Generate a paired EXP05 realization without selecting favorable seeds.

    ``gaussian`` uses sigma_low=sqrt(density_ratio)*sigma_high: the input
    ratio is the theoretical peak-density ratio, rather than a sigma ratio.
    By default centroid distance/(sigma_high+sigma_low) is held constant;
    changing covariance can still change overlap and this is recorded.

    ``surrounding`` places a Gaussian core inside a uniform annulus, inspired
    by Appendix C.7.2. Its ratio is Gaussian peak / uniform annulus density,
    not an exact reproduction of Figure 12. ``bridge`` (also ``background``)
    adds unlabeled points to fixed core samples. ``legitimate`` consists of
    two dumbbell classes with fully labeled corridors. Nuisance ratios use
    the total number of core samples as denominator. Counts are rounded.
    Independent RNG streams keep core samples fixed across nuisance levels.
    """
    if isinstance(n_per_cluster, (bool, np.bool_)) or int(n_per_cluster) != n_per_cluster or n_per_cluster < 4:
        raise ValueError("n_per_cluster must be an integer >= 4")
    n = int(n_per_cluster)
    if isinstance(seed, (bool, np.bool_)) or int(seed) != seed or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name, value in (("density_ratio", density_ratio), ("bridge_ratio", bridge_ratio), ("noise_ratio", noise_ratio)):
        if not np.isfinite(value) or value < 0 or name == "density_ratio" and value < 1:
            raise ValueError(f"Invalid {name}")
    supported = {"gaussian", "surrounding", "bridge", "background", "legitimate", "moons"}
    if family not in supported:
        raise ValueError(f"Unknown ablation family: {family}")
    allowed = {"sigma_high", "separation", "separation_controlled", "core_sigma",
               "bridge_width", "annulus_inner", "corridor_fraction", "class_separation", "moon_noise"}
    unexpected = set(kwargs) - allowed
    if unexpected:
        raise ValueError(f"Unknown dataset parameters: {sorted(unexpected)}")
    for name, value in kwargs.items():
        if name == "separation_controlled":
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("separation_controlled must be boolean")
        elif not np.isfinite(value) or value < 0 or value == 0 and name not in {"annulus_inner", "bridge_width", "moon_noise"}:
            raise ValueError(f"Invalid positive geometry parameter: {name}")
    core_rng, bridge_rng, noise_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)]
    metadata = {"family": family, "dataset_seed": int(seed), "n_per_cluster": n,
                "density_ratio": float(density_ratio), "bridge_ratio": float(bridge_ratio),
                "noise_ratio": float(noise_ratio), "dimension": 2,
                "preprocessing": "none; controlled Euclidean geometry",
                "nuisance_ratio_denominator": "number of core samples",
                "rng": "numpy.default_rng; SeedSequence(seed).spawn(3)",
                "generation_parameters": dict(kwargs)}
    y = np.repeat([0, 1], n)
    roles = np.full(2 * n, "core", dtype="<U12")
    if family == "gaussian":
        sigma_high = float(kwargs.get("sigma_high", .18))
        sigma_low = sigma_high * np.sqrt(density_ratio)
        separation = float(kwargs.get("separation", 2.5))
        controlled = bool(kwargs.get("separation_controlled", True))
        distance = separation * (sigma_high + sigma_low) if controlled else separation
        means = np.array([[-distance / 2, 0.], [distance / 2, 0.]])
        X = np.vstack([core_rng.normal(means[0], sigma_high, (n, 2)),
                       core_rng.normal(means[1], sigma_low, (n, 2))])
        midpoint_error = .5 * (ndtr(-distance / (2 * sigma_high)) + ndtr(-distance / (2 * sigma_low)))
        metadata.update(sigma_high=sigma_high, sigma_low=float(sigma_low),
                        theoretical_peak_density_ratio=float(density_ratio),
                        centroid_distance=float(distance),
                        distance_over_sum_sigmas=float(distance / (sigma_high + sigma_low)),
                        separation_controlled=controlled,
                        nearest_centroid_population_error=float(midpoint_error),
                        confound="Unequal covariance changes class-specific overlap despite shared distance/(sum sigmas).")
    elif family == "surrounding":
        sigma = float(kwargs.get("sigma_high", .18))
        inner = float(kwargs.get("annulus_inner", .25))
        outer = float(np.sqrt(inner ** 2 + 2 * sigma ** 2 * density_ratio))
        radius = np.sqrt(core_rng.uniform(inner ** 2, outer ** 2, n))
        angle = core_rng.uniform(0, 2 * np.pi, n)
        X = np.vstack([core_rng.normal(0, sigma, (n, 2)),
                       np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])])
        metadata.update(sigma_high=sigma, annulus_inner=inner, annulus_outer=outer,
                        theoretical_peak_density_ratio=float(density_ratio),
                        density_ratio_definition="Gaussian center density / uniform annulus density; equal class sizes",
                        reference="Synthetic structure inspired by Appendix C.7.2; not exact Figure 12 reproduction",
                        gaussian_mass_outside_annulus_inner=float(np.exp(-inner ** 2 / (2 * sigma ** 2))),
                        confound="Gaussian tails overlap the annulus; outer radius changes with density contrast.")
    elif family in {"bridge", "background"}:
        sigma = float(kwargs.get("core_sigma", .35))
        distance = float(kwargs.get("separation", 3.2))
        if distance <= 2 * sigma:
            raise ValueError("Bridge separation must exceed two core sigmas")
        X = np.vstack([core_rng.normal([-distance / 2, 0], sigma, (n, 2)),
                       core_rng.normal([distance / 2, 0], sigma, (n, 2))])
        count = int(np.rint(2 * n * bridge_ratio))
        width = float(kwargs.get("bridge_width", .08))
        bridge = np.column_stack([bridge_rng.uniform(-distance / 2 + sigma, distance / 2 - sigma, count),
                                  bridge_rng.normal(0, width, count)])
        X = np.vstack([X, bridge])
        y = np.concatenate([y, np.full(count, -1)])
        roles = np.concatenate([roles, np.full(count, "bridge")])
        metadata.update(core_sigma=sigma, centroid_distance=distance,
                        bridge_length=distance - 2 * sigma, bridge_width=width,
                        n_bridge=count, actual_bridge_ratio=count / (2 * n),
                        bridge_density_claim="Must be checked using estimated rho; ratio alone does not imply low density.")
    elif family == "legitimate":
        fraction = float(kwargs.get("corridor_fraction", bridge_ratio if bridge_ratio else .15))
        if not 0 < fraction < .8:
            raise ValueError("corridor_fraction must be in (0, .8)")
        sigma = float(kwargs.get("core_sigma", .25))
        separation = float(kwargs.get("class_separation", 2.4))
        corridor_count = max(1, int(np.rint(n * fraction)))
        left = n // 2
        right = n - left
        pieces, role_pieces = [], []
        for height in (-separation / 2, separation / 2):
            pieces.append(np.vstack([core_rng.normal([-1.5, height], sigma, (left, 2)),
                                     core_rng.normal([1.5, height], sigma, (right, 2)),
                                     np.column_stack([bridge_rng.uniform(-1.5, 1.5, corridor_count),
                                                      bridge_rng.normal(height, .06, corridor_count)])]))
            role_pieces.append(np.array(["core"] * (left + right) + ["legitimate"] * corridor_count))
        X, roles = np.vstack(pieces), np.concatenate(role_pieces)
        y = np.repeat([0, 1], n + corridor_count)
        metadata.update(core_sigma=sigma, class_separation=separation,
                        corridor_fraction=fraction, actual_legitimate_ratio=corridor_count / n,
                        n_legitimate_corridor=2 * corridor_count,
                        corridor_label_policy="Same class as its two dense lobes; included in evaluation")
    else:
        # Counts encode a sampling-density imbalance; unlike Gaussian peak
        # ratios this is not an analytical density ratio in ambient R^2.
        moon_noise = float(kwargs.get("moon_noise", .05))
        X, y = make_moons(n_samples=(n, max(4, int(np.rint(n / density_ratio)))),
                          noise=moon_noise, random_state=int(seed))
        roles = np.full(len(X), "core", dtype="<U12")
        metadata.update(density_ratio_definition="Nominal sample-count ratio on equal-length arcs; not ambient peak density", moon_noise=moon_noise)
    if noise_ratio:
        core_count = int(np.sum(roles == "core"))
        count = int(np.rint(core_count * noise_ratio))
        # Fixed bounds per family avoid changing noise distribution with seed.
        bound = max(3., float(np.sqrt(density_ratio))) if family == "surrounding" else 4.
        noise = noise_rng.uniform(-bound, bound, (count, 2))
        X = np.vstack([X, noise])
        y = np.concatenate([y, np.full(count, -1)])
        roles = np.concatenate([roles, np.full(count, "noise")])
        metadata.update(n_noise=count, actual_noise_ratio=count / core_count, noise_bounds=[-bound, bound])
    if not np.isfinite(X).all():
        raise ValueError("Generated features must be finite")
    data = AblationDataset(np.asarray(X, dtype=float), np.asarray(y, dtype=np.intp),
                           np.asarray(y >= 0), np.asarray(roles, dtype="<U12"), metadata)
    metadata.update(n_samples=len(X), n_evaluated=int(data.evaluation_mask.sum()),
                    n_clusters=data.n_clusters, dataset_sha256=dataset_digest(data))
    return data
