"""CPU regression for the Euler states saved during a policy query."""

import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flow_sampling import euler_sample


class FlowSamplingTests(unittest.TestCase):
    def test_rotating_capture_preserves_fixed_noise_actions(self):
        noise = torch.randn((2, 50, 32), generator=torch.Generator().manual_seed(84123))
        num_steps = 5

        def velocity(x, t):
            return 0.3 * x + t[:, None, None]

        # Reference the original fixed-noise sampler, including its float32 time accumulation.
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32)
        time = torch.tensor(1.0)
        final = noise
        visited = []
        for _ in range(num_steps):
            visited.append((final, time))
            final = final + dt * velocity(final, time.expand(noise.shape[0]))
            time = time + dt

        plain, no_capture = euler_sample(velocity, noise, num_steps)
        self.assertIsNone(no_capture)
        self.assertTrue(torch.equal(plain, final))
        for query_id in range(2 * num_steps):
            k = query_id % num_steps
            actions, (x_t, t) = euler_sample(velocity, noise, num_steps, capture_step=k)
            self.assertEqual(x_t.shape, (2, 50, 32))
            self.assertTrue(torch.equal(x_t, visited[k][0]))
            self.assertTrue(torch.equal(t, visited[k][1]))
            self.assertTrue(torch.equal(actions, plain))

    def test_invalid_steps(self):
        noise = torch.zeros((1, 50, 32))
        for num_steps, k in [(0, None), (5, -1), (5, 5)]:
            with self.subTest(num_steps=num_steps, k=k), self.assertRaises(ValueError):
                euler_sample(None, noise, num_steps, capture_step=k)


if __name__ == "__main__":
    unittest.main()
