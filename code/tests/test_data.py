import torch

import data
from config import Config
from rng import derive_seed, make_generator


def test_derive_seed() -> None:
    assert derive_seed(3, 1) == derive_seed(3, 1)
    assert derive_seed(3, 1) != derive_seed(3, 2)
    assert derive_seed(1) != derive_seed(2)


def test_data_is_a_pure_function_of_the_config() -> None:
    cfg = Config()
    assert torch.equal(data.make_task_array(cfg), data.make_task_array(cfg))
    a, b = data.make_ood_eval_set(cfg), data.make_ood_eval_set(cfg)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_task_array_shape_and_nesting() -> None:
    cfg = Config()
    tasks = data.make_task_array(cfg)
    assert tasks.shape == (cfg.num_tasks_max, cfg.d)
    # T_M = first M rows, so T_1 ⊆ T_2 ⊆ ...: a larger array keeps the prefix
    small = data.sample_task_array(make_generator(cfg.seed_tasks), 16, cfg.d)
    assert torch.equal(small, tasks[:16])


def test_sample_batch_uses_given_tasks() -> None:
    tasks = torch.randn(5, 8)
    xs, ys, ws = data.sample_batch(tasks, 256, make_generator(0), 16, 8, 0.125)
    assert xs.shape == (256, 16, 8) and ys.shape == (256, 16, 1)
    assert ((ws[:, None, :] == tasks[None]).all(-1)).any(-1).all()


def test_sample_batch_noise_variance() -> None:
    sigma2 = 0.125
    xs, ys, ws = data.sample_batch(None, 4096, make_generator(0), 16, 8, sigma2)
    resid = ys - xs @ ws.unsqueeze(-1)
    assert abs(resid.var().item() - sigma2) < 0.01
    assert abs(ws.var().item() - 1.0) < 0.05  # fresh N(0, I) tasks


def test_ood_set_tasks_are_not_training_tasks() -> None:
    cfg = Config()
    _, _, ws = data.make_ood_eval_set(cfg)
    tasks = data.make_task_array(cfg)
    assert not (ws[:, None, :] == tasks[None]).all(-1).any()
