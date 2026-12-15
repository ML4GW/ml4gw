import math

import numpy as np
import pytest
import torch
from astropy.cosmology import Planck18
from bilby.core.utils.random import seed as bilby_seed
from bilby.gw.prior import UniformComovingVolume, UniformSourceFrame
from scipy import optimize, stats
from torch.distributions import Uniform

from ml4gw import distributions

# TODO: for all tests, how to validate that
# distribution has the expected shape?


def test_log_uniform(seed_everything):
    sampler = distributions.LogUniform(math.e, math.e**2)
    samples = sampler.sample((10,))
    assert len(samples) == 10
    assert ((torch.e <= samples) & (samples <= torch.e**2)).all()

    # check that the mean is roughly correct
    # (within three standard deviations)
    num_samples = 100000
    samples = sampler.sample((num_samples,))
    log_samples = np.log(samples)

    mean = log_samples.mean().item()
    variance = 4 / 12
    sample_variance = variance / (num_samples - 1)
    sample_std = sample_variance**0.5
    assert abs(mean - 1.5) < (3 * sample_std)


def test_log_normal(seed_everything):
    mu = 0
    sigma = 1
    sampler = distributions.LogNormal(mu, sigma, low=0)
    samples = sampler.sample((10,))
    assert len(samples) == 10
    assert sampler.support() is not None
    assert (samples > 0).all()

    # check that the mean is roughly correct
    # (within three standard deviations)
    num_samples = 100000
    samples = sampler.sample((num_samples,))
    mean = samples.mean().item()
    expected_mean = np.exp(mu + (sigma**2) / 2)

    variance = (np.exp(sigma**2) + 1) * np.exp(2 * mu + sigma**2)
    sample_variance = variance / (num_samples - 1)
    sample_std = sample_variance**0.5
    assert abs(mean - expected_mean) < (3 * sample_std)


def test_sine(seed_everything):
    sampler = distributions.Sine()
    samples = sampler.sample((10,))
    assert len(samples) == 10
    assert ((0 <= samples) & (samples <= math.pi)).all()
    # test correct normalization
    eps = 1e-6
    angles = torch.linspace(0 + eps, math.pi - eps, 1000)
    log_probs = sampler.log_prob(angles)
    probs = torch.exp(log_probs)
    integral = torch.trapz(probs, angles)
    assert integral == pytest.approx(1, rel=1e-2)

    # test normalization on limited angle range
    low, high = torch.pi / 4, torch.pi / 2
    sampler = distributions.Sine(low, high)
    angles = torch.linspace(low + eps, high - eps, 1000)
    log_probs = sampler.log_prob(angles)
    probs = torch.exp(log_probs)
    integral = torch.trapz(probs, angles)
    assert integral == pytest.approx(1, rel=1e-2)

    with pytest.raises(
        ValueError, match=r"Sine distribution only supports angles between"
    ):
        distributions.Sine(-3, 5)
    with pytest.raises(
        ValueError, match=r"Lower bound must be less than upper bound"
    ):
        distributions.Sine(5, -3)


def test_sine_log_prob_is_neg_inf_at_zero_and_pi():
    log_prob = distributions.Sine().log_prob(torch.tensor([0.0, math.pi]))
    assert (log_prob == -torch.inf).all()


def test_cosine(seed_everything):
    sampler = distributions.Cosine()
    samples = sampler.sample((10,))
    assert len(samples) == 10
    assert ((-math.pi / 2 <= samples) & (samples <= math.pi / 2)).all()

    # test correct normalization
    eps = 1e-6
    angles = torch.linspace(-math.pi / 2 + eps, math.pi / 2 - eps, 1000)
    log_probs = sampler.log_prob(angles)
    probs = torch.exp(log_probs)
    integral = torch.trapz(probs, angles)
    assert integral == pytest.approx(1, rel=1e-2)

    sampler = distributions.Cosine(0, math.pi / 2)
    angles = torch.linspace(0, math.pi / 2 - eps, 1000)
    log_probs = sampler.log_prob(angles)
    probs = torch.exp(log_probs)
    integral = torch.trapz(probs, angles)
    assert integral == pytest.approx(1, rel=1e-2)

    with pytest.raises(
        ValueError, match=r"Cosine distribution only supports angles between"
    ):
        distributions.Cosine(-3, 5)
    with pytest.raises(
        ValueError, match=r"Lower bound must be less than upper bound"
    ):
        distributions.Cosine(5, -3)


def test_cosine_log_prob_is_neg_inf_at_plus_minus_pi_over_two():
    log_prob = distributions.Cosine().log_prob(
        torch.tensor([-math.pi / 2, math.pi / 2])
    )
    assert (log_prob == -torch.inf).all()


def test_power_law(seed_everything):
    """Test PowerLaw distribution"""

    with pytest.raises(ValueError, match=r"Index of 0 is the same as Uniform"):
        distributions.PowerLaw(0, 100, index=0)

    ref_snr = 8
    sampler = distributions.PowerLaw(ref_snr, float("inf"), index=-4)
    samples = sampler.sample((100000,)).numpy()
    # check x^-4 behavior
    counts, ebins = np.histogram(samples, bins=1000)
    bins = ebins[1:] + ebins[:-1]
    bins *= 0.5

    def foo(x, a, b):
        return a * x**b

    popt, _ = optimize.curve_fit(foo, bins, counts)
    # popt[1] is the index
    assert popt[1] == pytest.approx(-4, rel=1e-1)

    min_dist = 10
    max_dist = 1000
    uniform_in_volume = distributions.PowerLaw(min_dist, max_dist, index=2)
    samples = uniform_in_volume.sample((100000,)).numpy()
    # check d^2 behavior
    counts, ebins = np.histogram(samples, bins=1000)
    bins = ebins[1:] + ebins[:-1]
    bins *= 0.5

    popt, _ = optimize.curve_fit(foo, bins, counts)
    # popt[1] is the index
    assert popt[1] == pytest.approx(2, rel=1e-1)

    # test 1/x distribution
    inverse_in_distance = distributions.PowerLaw(min_dist, max_dist, index=-1)
    samples = inverse_in_distance.sample((100000,)).numpy()
    counts, ebins = np.histogram(samples, bins=1000)
    bins = ebins[1:] + ebins[:-1]
    bins *= 0.5
    popt, _ = optimize.curve_fit(foo, bins, counts)

    assert popt[1] == pytest.approx(-1, rel=1e-1)


def test_power_law_log_prob_outside_range_is_neg_inf():
    sampler = distributions.PowerLaw(10, 100, index=-1)
    log_prob = sampler.log_prob(torch.tensor([0.0, 5.0, 101.0]))
    assert (log_prob == -torch.inf).all()


def test_delta_function(seed_everything):
    sampler = distributions.DeltaFunction(peak=20)
    samples = sampler.sample((10,))
    assert (samples == 20).all()


def test_uniform_chirp_distance(seed_everything):
    reference_chirp_mass = 1.4
    num_samples = 10_000
    minimum = 100
    maximum = 1000
    chirp_mass_low, chirp_mass_high = 10, 100
    distribution = distributions.UniformChirpDistance(
        Uniform(chirp_mass_low, chirp_mass_high),
        minimum,
        maximum,
        reference_chirp_mass,
    )
    samples = distribution.sample((num_samples,))
    assert samples.shape == (num_samples, 2)
    chirp_mass, luminosity_distance = samples[:, 0], samples[:, 1]

    reference = stats.uniform(
        loc=chirp_mass_low, scale=chirp_mass_high - chirp_mass_low
    )
    _, p_value = stats.kstest(chirp_mass.numpy(), reference.cdf)
    assert p_value > 1e-3

    scale = (chirp_mass / reference_chirp_mass) ** (5 / 6)
    chirp_distance = luminosity_distance / scale
    assert (chirp_distance >= minimum).all()
    assert (chirp_distance <= maximum).all()

    reference = stats.uniform(loc=minimum, scale=maximum - minimum)
    _, p_value = stats.kstest(chirp_distance.numpy(), reference.cdf)
    assert p_value > 1e-3

    # chirp distance should be independent of chirp mass
    median = chirp_mass.median()
    _, p_value = stats.ks_2samp(
        chirp_distance[chirp_mass < median].numpy(),
        chirp_distance[chirp_mass >= median].numpy(),
    )
    assert p_value > 1e-3


def test_negative_reference_chirp_mass_raises():
    reference_chirp_mass = -10
    minimum = 100
    maximum = 1000
    chirp_mass_low, chirp_mass_high = 10, 100
    with pytest.raises(ValueError, match="must be greater than 0"):
        distributions.UniformChirpDistance(
            Uniform(chirp_mass_low, chirp_mass_high),
            minimum,
            maximum,
            reference_chirp_mass,
        )


def test_uniform_chirp_distance_log_prob():
    reference_chirp_mass = 1.4
    minimum = 100
    maximum = 1000
    chirp_mass_prior = Uniform(1, 100, validate_args=False)
    distribution = distributions.UniformChirpDistance(
        chirp_mass_prior, minimum, maximum, reference_chirp_mass
    )

    # negative mass, in bounds, in bounds, below minimum, above maximum,
    # in bounds, chirp mass outside of its prior
    chirp_mass = torch.tensor([-5.0, 1.4, 10.0, 10.0, 10.0, 50.0, 200.0])
    chirp_distance = torch.tensor(
        [500.0, 500.0, 100.0, 99.0, 1001.0, 999.0, 500.0]
    )

    scale = (chirp_mass / reference_chirp_mass) ** (5 / 6)
    luminosity_distance = chirp_distance * scale
    value = torch.stack([chirp_mass, luminosity_distance], dim=-1)

    log_prob = distribution.log_prob(value)
    assert log_prob.shape == chirp_mass.shape

    expected = chirp_mass_prior.log_prob(chirp_mass) - torch.log(
        scale * (maximum - minimum)
    )
    in_bounds = torch.tensor([False, True, True, False, False, True, False])
    torch.testing.assert_close(log_prob[in_bounds], expected[in_bounds])
    assert (log_prob[~in_bounds] == -torch.inf).all()

    with pytest.raises(ValueError, match="Expected value with shape"):
        distribution.log_prob(value[:, :1])


def test_uniform_chirp_distance_delta_limit(seed_everything):
    """
    With equal minimum and maximum, every sample has the same chirp
    distance, so luminosity distance is solely a function of chirp
    mass. For a uniform chirp mass prior, the density of d_L is a
    power law with index 1/5.
    """
    reference_chirp_mass = 1.4
    num_samples = 10_000
    chirp_distance = 500.0
    chirp_mass_low, chirp_mass_high = 1.0, 3.0
    chirp_mass_prior = Uniform(chirp_mass_low, chirp_mass_high)

    distribution = distributions.UniformChirpDistance(
        chirp_mass_prior,
        chirp_distance,
        chirp_distance,
        reference_chirp_mass,
    )
    luminosity_distance = distribution.sample((num_samples,))[:, 1]

    def to_distance(chirp_mass):
        return chirp_distance * (chirp_mass / reference_chirp_mass) ** (5 / 6)

    low = to_distance(chirp_mass_low)
    high = to_distance(chirp_mass_high)

    def cdf(x):
        return (x**1.2 - low**1.2) / (high**1.2 - low**1.2)

    _, p_value = stats.kstest(luminosity_distance.numpy(), cdf)
    assert p_value > 1e-3


class TestCosmologyDistributions:
    # bilby randomness currently comes into play in
    # only this test, so set the seed separately from
    # the `seed_everything` fixture so that we don't
    # get too constrained in finding a seed that passes
    # every random test.
    bilby_seed(123456789)

    @pytest.fixture
    def num_samples(self):
        return 1000

    @pytest.fixture
    def num_trials(self):
        return 1000

    @pytest.fixture
    def alpha(self):
        return 0.05

    @pytest.fixture(params=[False])
    def source_frame_time(self, request):
        return request.param

    @pytest.fixture
    def boundaries(self):
        return {
            "redshift": (0, 5),
            "comoving_distance": (1000, 2000),
            "luminosity_distance": (10000, 45000),
        }

    def test_uniform_comoving_volume(
        self, seed_everything, boundaries, num_samples, num_trials, alpha
    ):
        alpha = 0.05
        for distance_type, (minimum, maximum) in boundaries.items():
            ml4gw_dist = distributions.UniformComovingVolume(
                minimum=minimum,
                maximum=maximum,
                distance_type=distance_type,
            )
            bilby_dist = UniformComovingVolume(
                minimum=minimum, maximum=maximum, name=distance_type
            )

            ml4gw_samples = ml4gw_dist.sample((num_samples,))
            assert ml4gw_samples.shape == (num_samples,)

            # Not sure that this is the ideal way to test this
            count = 0
            for _ in range(num_trials):
                ml4gw_samples = ml4gw_dist.sample((num_samples,))
                bilby_samples = bilby_dist.sample(num_samples)
                _, p_value = stats.ks_2samp(
                    ml4gw_samples.numpy(), bilby_samples
                )
                if p_value < alpha:
                    count += 1

            mean = num_trials * alpha
            sigma = (num_trials * alpha * (1 - alpha)) ** 0.5
            assert abs(count - mean) < 3 * sigma

            # Compare log probability between ml4gw and bilby
            # using the same samples
            ml4gw_log_prob = ml4gw_dist.log_prob(ml4gw_samples)
            bilby_log_prob = bilby_dist.ln_prob(ml4gw_samples)
            assert np.allclose(
                ml4gw_log_prob.numpy(), bilby_log_prob, rtol=1e-2
            )

            # Check that the luminosity distance calculation
            # matches astropy's
            z_grid = ml4gw_dist.z_grid.numpy()
            ml4gw_dl = ml4gw_dist.luminosity_dist_grid.numpy()
            astropy_dl = Planck18.luminosity_distance(z_grid).value
            assert np.allclose(ml4gw_dl, astropy_dl, rtol=1e-2)

    def test_rate_evolution(
        self, seed_everything, boundaries, num_samples, num_trials, alpha
    ):
        alpha = 0.05

        def rate_function(z):
            return 1 / (1 + z)

        for distance_type, (minimum, maximum) in boundaries.items():
            ml4gw_dist = distributions.RateEvolution(
                rate_function=rate_function,
                minimum=minimum,
                maximum=maximum,
                distance_type=distance_type,
            )
            bilby_dist = UniformSourceFrame(
                minimum=minimum, maximum=maximum, name=distance_type
            )

            ml4gw_samples = ml4gw_dist.sample((num_samples,))
            assert ml4gw_samples.shape == (num_samples,)

            # Not sure that this is the ideal way to test this
            count = 0
            for _ in range(num_trials):
                ml4gw_dist.sample((num_samples,))
                bilby_samples = bilby_dist.sample(num_samples)
                _, p_value = stats.ks_2samp(
                    ml4gw_samples.numpy(), bilby_samples
                )
                if p_value < alpha:
                    count += 1

            mean = num_trials * alpha
            sigma = num_trials * alpha * (1 - alpha)
            assert abs(count - mean) < 3 * sigma

            # Compare log probability between ml4gw and bilby
            # using the same samples
            ml4gw_log_prob = ml4gw_dist.log_prob(ml4gw_samples)
            bilby_log_prob = bilby_dist.ln_prob(ml4gw_samples)
            assert np.allclose(
                ml4gw_log_prob.numpy(), bilby_log_prob, rtol=1e-2
            )

    def test_raises_errors(self):
        with pytest.raises(ValueError, match=r"Distance type must be*"):
            distributions.UniformComovingVolume(
                minimum=0, maximum=5, distance_type="dummy"
            )

        with pytest.raises(ValueError, match=r"Maximum redshift*"):
            distributions.UniformComovingVolume(
                minimum=0, maximum=6, distance_type="redshift"
            )
