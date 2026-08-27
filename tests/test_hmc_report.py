import unittest

import torch

from acousticsim.benchmark.hmc_estimation import (
    TRUE_ALPHA, TRUE_RHO, TRUE_SHARE,
)
from acousticsim.core.calibration_grad import calibrate_grad
from acousticsim.core.calibration_hmc import (
    calibrate_hmc, effective_sample_size, hmc_sample,
)
from acousticsim.core.inference import (
    ALPHA_REF, EstimationProblem, ForwardModel, derived_rho,
    make_log_posterior, material_rows, unpack,
)
from acousticsim.core.acoustics import paths_to_rir
from acousticsim.core.data import AcousticPaths, SimulationConfig
from acousticsim.core.scenes import shoebox_gaussians

BANDS = torch.tensor([125., 250., 500., 1000., 2000., 4000.])


def _direct_rir(model, reflect, share, alpha, scale):
    """Reference synthesis: rebuild explicit per-path gains on the frozen
    geometry and run them through the real ``paths_to_rir`` pipeline."""
    diffuse = model.frozen_paths.diffuse_mask()
    orders = model.orders
    spec = (reflect * (1 - share))[None, :] ** (orders[:, None] / 2)
    diff = reflect[None, :] ** (orders[:, None] / 2) * share.sqrt()[None, :]
    coef = torch.where(diffuse[:, None], diff, spec)
    gains = scale * model.base * coef \
        * torch.exp(-alpha * model.lengths)[:, None]
    frozen = model.frozen_paths
    paths = AcousticPaths(
        model.lengths, model.arrivals, frozen.directions, gains,
        frozen.reflection_orders, frozen.cluster_history,
        diffuse=frozen.diffuse,
    )
    return paths_to_rir(paths, model.bands, model.config)[0]


class HmcSamplerTests(unittest.TestCase):
    def test_recovers_gaussian_target(self):
        # 3D Gaussian with distinct scales; HMC must recover mean and std.
        mean = torch.tensor([1., -2., .5], dtype=torch.float64)
        std = torch.tensor([.5, 2., 1.], dtype=torch.float64)

        def logp(z):
            return -(((z - mean) / std) ** 2).sum() / 2

        chain, acceptance, step = hmc_sample(
            logp, torch.zeros(3, dtype=torch.float64),
            warmup=300, samples=600, leapfrog=12, seed=3,
        )
        self.assertGreater(acceptance, .5)
        self.assertGreater(step, 0)
        torch.testing.assert_close(chain.mean(0), mean, atol=.25, rtol=0)
        torch.testing.assert_close(chain.std(0), std, atol=.4, rtol=.35)

    def test_ess_detects_correlation(self):
        generator = torch.Generator().manual_seed(0)
        independent = torch.randn(500, generator=generator, dtype=torch.float64)
        correlated = torch.cumsum(independent, 0) / 10
        self.assertGreater(
            effective_sample_size(independent),
            5 * effective_sample_size(correlated),
        )


class ParameterizationTests(unittest.TestCase):
    def test_unpack_transforms(self):
        reflect, share, alpha, scale, sigma = unpack(
            torch.zeros(15, dtype=torch.float64), 2., 3.,
        )
        torch.testing.assert_close(
            reflect, torch.full((6,), .5, dtype=torch.float64))
        torch.testing.assert_close(
            share, torch.full((6,), .5, dtype=torch.float64))
        self.assertAlmostEqual(float(alpha), ALPHA_REF)
        self.assertAlmostEqual(float(scale), 2.)
        self.assertAlmostEqual(float(sigma), 3.)

    def test_material_rows_and_derived_rho(self):
        reflect = torch.tensor([.81, .72], dtype=torch.float64)
        share = torch.tensor([1 / 9, 0.], dtype=torch.float64)
        rows = material_rows(reflect, share)
        torch.testing.assert_close(
            rows.sum(-1), torch.ones(2, dtype=torch.float64))
        torch.testing.assert_close(
            rows[:, 1], torch.tensor([.72, .72], dtype=torch.float64))
        torch.testing.assert_close(
            derived_rho(reflect, share),
            torch.full((2,), TRUE_RHO, dtype=torch.float64))
        self.assertEqual(TRUE_SHARE, 0.)


class ForwardModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = SimulationConfig(
            rir_seconds=.1, excitation_kernel="acoustix-sinc",
            fractional_delay="acoustix",
        )
        surface = shoebox_gaussians(spacing=.4, dtype=torch.float64)
        cls.model = ForwardModel(
            surface, torch.tensor([1.2, 1.5, 1.4], dtype=torch.float64),
            torch.tensor([4.7, 3.6, 1.2], dtype=torch.float64),
            cls.config, BANDS, max_order=2,
        )

    def test_generation_material_reduction(self):
        # Default material [.18, .72, .09, .01] -> R = .81, d = 1/9, and the
        # derived specular amplitude matches the AcoustiX-matched sqrt(.72).
        torch.testing.assert_close(
            self.model.gen_reflect,
            torch.full((6,), .81, dtype=torch.float64), atol=1e-6, rtol=0)
        torch.testing.assert_close(
            derived_rho(self.model.gen_reflect, self.model.gen_share),
            torch.full((6,), TRUE_RHO, dtype=torch.float64), atol=1e-6, rtol=0)

    def test_configured_parameters_give_finite_rir(self):
        rir = self.model.rir(
            self.model.gen_reflect, self.model.gen_share,
            torch.tensor(TRUE_ALPHA), torch.tensor(1.),
        )
        self.assertTrue(torch.isfinite(rir).all())
        self.assertGreater(float(rir.abs().max()), 0)

    def test_posterior_gradient_flows_to_all_parameters(self):
        observed = self.model.rir(
            self.model.gen_reflect, self.model.gen_share,
            torch.tensor(TRUE_ALPHA), torch.tensor(1.),
        )
        log_posterior = make_log_posterior(self.model, observed, 1., .01)
        z = torch.zeros(15, dtype=torch.float64, requires_grad=True)
        value = log_posterior(z)
        grad, = torch.autograd.grad(value, z)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs() > 0).any())

    def test_self_calibration_recovers_reflectivity(self):
        # Observation generated by the forward model itself with known
        # parameters: a short HMC run must land near the derived rho.
        true_reflect = torch.full((6,), .65, dtype=torch.float64)
        true_share = torch.full((6,), 1 / 9, dtype=torch.float64)
        true_rho = float(derived_rho(true_reflect, true_share)[0])
        observed = self.model.rir(
            true_reflect, true_share, torch.tensor(TRUE_ALPHA), torch.tensor(1.))
        generator = torch.Generator().manual_seed(1)
        observed = observed + .01 * observed.abs().max() * torch.randn(
            observed.shape, generator=generator, dtype=torch.float64,
        )
        sigma_ref = float(.01 * observed.abs().max())
        log_posterior = make_log_posterior(self.model, observed, 1., sigma_ref)
        chain, acceptance, _ = hmc_sample(
            log_posterior, torch.zeros(15, dtype=torch.float64),
            warmup=60, samples=90, leapfrog=8, seed=5,
        )
        self.assertGreater(acceptance, .3)
        rho_chain = derived_rho(
            torch.sigmoid(chain[:, :6]), torch.sigmoid(chain[:, 6:12]))
        self.assertLess(float((rho_chain.mean(0) - true_rho).abs().mean()), .12)
        alpha_mean = float((torch.exp(chain[:, -3]) * ALPHA_REF).mean())
        self.assertLess(alpha_mean, 5e-3)

    def test_frozen_synthesis_matches_direct_paths_to_rir(self):
        # The precomputed order/band/Chebyshev spectra must reproduce the
        # real paths_to_rir pipeline for band-varying material and a wide
        # range of air absorption values (Chebyshev interpolation accuracy).
        reflect = torch.tensor([.9, .85, .8, .75, .7, .65], dtype=torch.float64)
        share = torch.full((6,), .12, dtype=torch.float64)
        scale = torch.tensor(1.3, dtype=torch.float64)
        for alpha in (1e-4, 3e-3, 2e-2):
            alpha = torch.tensor(alpha, dtype=torch.float64)
            fast = self.model.rir(reflect, share, alpha, scale)
            reference = _direct_rir(self.model, reflect, share, alpha, scale)
            torch.testing.assert_close(
                fast, reference, rtol=1e-9,
                atol=1e-11 * float(reference.abs().max()),
            )


class CalibrationInterfaceTests(unittest.TestCase):
    """calibrate_grad and calibrate_hmc consume the same EstimationProblem
    (and z0) and return the same EstimationResult shape."""

    @classmethod
    def setUpClass(cls):
        cls.config = SimulationConfig(
            rir_seconds=.1, excitation_kernel="acoustix-sinc",
            fractional_delay="acoustix",
        )
        surface = shoebox_gaussians(spacing=.4, dtype=torch.float64)
        cls.model = ForwardModel(
            surface, torch.tensor([1.2, 1.5, 1.4], dtype=torch.float64),
            torch.tensor([4.7, 3.6, 1.2], dtype=torch.float64),
            cls.config, BANDS, max_order=2,
        )

    def test_grad_and_hmc_share_problem_and_result_shape(self):
        true_reflect = torch.full((6,), .65, dtype=torch.float64)
        true_share = torch.full((6,), 1 / 9, dtype=torch.float64)
        true_rho = float(derived_rho(true_reflect, true_share)[0])
        observed = self.model.rir(
            true_reflect, true_share, torch.tensor(TRUE_ALPHA), torch.tensor(1.))
        generator = torch.Generator().manual_seed(2)
        observed = observed + .01 * observed.abs().max() * torch.randn(
            observed.shape, generator=generator, dtype=torch.float64,
        )
        sigma_ref = float(.01 * observed.abs().max())
        problem = EstimationProblem(self.model, observed, 1., sigma_ref)
        self.assertEqual(problem.z_dim, 15)
        grad_result = calibrate_grad(problem, steps=300)
        losses = grad_result.diagnostics["losses"]
        self.assertLess(losses[-1], losses[0])
        self.assertLess(
            float((grad_result.parameters.rho - true_rho).abs().mean()), .05)
        self.assertLess(float(grad_result.parameters.alpha), 5e-3)
        # Same interface: the MAP vector seeds calibrate_hmc directly, and
        # the HMC result carries the same parameter container.
        hmc_result = calibrate_hmc(
            problem, z0=grad_result.z, warmup=30, samples=30, leapfrog=6,
            seed=3)
        self.assertGreater(hmc_result.diagnostics["acceptance"], .2)
        self.assertEqual(hmc_result.chain.shape, (30, 15))
        self.assertLess(
            float((hmc_result.parameters.rho - true_rho).abs().mean()), .06)
        torch.testing.assert_close(
            hmc_result.parameters.material.sum(-1),
            torch.ones(6, dtype=torch.float64))

    def test_from_observation_anchors_reference_scales(self):
        observed = 2.5 * self.model.rir(
            self.model.gen_reflect, self.model.gen_share,
            torch.tensor(self.config.air_absorption, dtype=torch.float64),
            torch.tensor(1., dtype=torch.float64))
        problem = EstimationProblem.from_observation(self.model, observed)
        self.assertAlmostEqual(problem.scale_ref, 2.5, places=6)
        self.assertAlmostEqual(problem.template_residual, 0., places=6)

    def test_simulator_gain_model_reproduces_traced_gains(self):
        # gain_model="simulator" keeps the traced gains (cover factors
        # included): at the generation material the fast synthesis equals
        # paths_to_rir on the frozen paths as-is.
        model = ForwardModel(
            shoebox_gaussians(spacing=.4, dtype=torch.float64),
            torch.tensor([1.2, 1.5, 1.4], dtype=torch.float64),
            torch.tensor([4.7, 3.6, 1.2], dtype=torch.float64),
            self.config, BANDS, max_order=2, gain_model="simulator",
        )
        fast = model.rir(
            model.gen_reflect, model.gen_share,
            torch.tensor(self.config.air_absorption, dtype=torch.float64),
            torch.tensor(1., dtype=torch.float64))
        frozen = model.frozen_paths
        # Reference: the simulator's own traced gains, with the model's
        # documented direct-arrival ceil rounding applied.
        reference = paths_to_rir(AcousticPaths(
            model.lengths, model.arrivals, frozen.directions,
            frozen.band_gains.to(torch.float64), frozen.reflection_orders,
            frozen.cluster_history, diffuse=frozen.diffuse,
        ), model.bands, model.config)[0]
        torch.testing.assert_close(
            fast, reference, rtol=1e-8,
            atol=1e-10 * float(reference.abs().max()))


class DiffuseForwardModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = SimulationConfig(
            rir_seconds=.1, excitation_kernel="acoustix-sinc",
            fractional_delay="acoustix",
            diffuse_enabled=True, diffuse_rays=128, diffuse_max_bounces=3,
        )
        surface = shoebox_gaussians(spacing=.4, dtype=torch.float64)
        cls.model = ForwardModel(
            surface, torch.tensor([1.2, 1.5, 1.4], dtype=torch.float64),
            torch.tensor([4.7, 3.6, 1.2], dtype=torch.float64),
            cls.config, BANDS, max_order=2,
        )

    def test_model_contains_diffuse_paths(self):
        self.assertGreater(self.model.diffuse_count, 0)
        self.assertEqual(
            self.model.path_count,
            self.model.specular_count + self.model.diffuse_count,
        )
        self.assertTrue(torch.isfinite(self.model.base).all())

    def test_diffuse_base_reproduces_traced_gains(self):
        # Multiplying the generation material/absorption back in must give
        # the simulator's own traced diffuse band gains.
        frozen = self.model.frozen_paths
        mask = frozen.diffuse_mask()
        regen = (
            self.model.gen_reflect[None] ** (self.model.orders[mask, None] / 2)
            * self.model.gen_share.sqrt()[None]
            * torch.exp(-self.config.air_absorption * self.model.lengths[mask])[:, None]
        )
        torch.testing.assert_close(
            self.model.base[mask] * regen,
            frozen.band_gains.to(torch.float64)[mask],
        )

    def test_configured_material_reproduces_simulator_rir(self):
        # At the generation material the diffuse rows reproduce the traced
        # gains exactly, so fast synthesis == direct synthesis == simulator.
        fast = self.model.rir(
            self.model.gen_reflect, self.model.gen_share,
            torch.tensor(self.config.air_absorption), torch.tensor(1.),
        )
        reference = _direct_rir(
            self.model, self.model.gen_reflect, self.model.gen_share,
            torch.tensor(self.config.air_absorption),
            torch.tensor(1., dtype=torch.float64),
        )
        torch.testing.assert_close(
            fast, reference, rtol=1e-9,
            atol=1e-11 * float(reference.abs().max()),
        )

    def test_frozen_synthesis_matches_direct_with_diffuse(self):
        # Sign randomization of diffuse paths and the split spectra must
        # agree with the real pipeline, not just the specular subset.
        reflect = torch.tensor([.88, .86, .84, .82, .8, .78], dtype=torch.float64)
        share = torch.tensor([.05, .08, .11, .14, .17, .2], dtype=torch.float64)
        alpha = torch.tensor(8e-4, dtype=torch.float64)
        scale = torch.tensor(.9, dtype=torch.float64)
        fast = self.model.rir(reflect, share, alpha, scale)
        reference = _direct_rir(self.model, reflect, share, alpha, scale)
        torch.testing.assert_close(
            fast, reference, rtol=1e-9,
            atol=1e-11 * float(reference.abs().max()),
        )

    def test_gradient_flows_through_diffuse_model(self):
        observed = self.model.rir(
            self.model.gen_reflect, self.model.gen_share,
            torch.tensor(TRUE_ALPHA), torch.tensor(1.),
        )
        log_posterior = make_log_posterior(self.model, observed, 1., .01)
        z = torch.zeros(15, dtype=torch.float64, requires_grad=True)
        grad, = torch.autograd.grad(log_posterior(z), z)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs() > 0).any())


if __name__ == "__main__":
    unittest.main()
