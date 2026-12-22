import numpy as np
import pytest

torch = pytest.importorskip("torch")

from learning.data import SPLITS, generate, make_spec          # noqa: E402
from learning.evaluate import probabilities                    # noqa: E402
from learning.models import MODELS                             # noqa: E402
from learning.streaming import CNN1DDetector, LSTMDetector     # noqa: E402


def test_splits_stay_out_of_evaluation_seeds():
    ranges = sorted((a, a + n) for a, n, _ in SPLITS.values())
    assert ranges[-1][1] <= 2000
    assert all(x[1] <= y[0] for x, y in zip(ranges, ranges[1:]))


@pytest.mark.parametrize("cls", [CNN1DDetector, LSTMDetector])
def test_streaming_matches_batched(tmp_path, cls):
    torch.manual_seed(0)
    net = MODELS[cls.name]().eval()
    ck = dict(model=cls.name, window=30, cols=list(range(10)), mean=torch.zeros(10), std=torch.ones(10),
              state=net.state_dict())
    torch.save(ck, tmp_path / "w.pt")
    det = cls(weights=str(tmp_path / "w.pt"), tau=0.0)
    f = np.random.default_rng(0).normal(size=(60, 10)).astype(np.float32)
    s = [det.update(r[:6], r[6:], 0.01)[1] for r in f]
    p = probabilities(ck, net, dict(t=np.zeros(60), features=f))
    np.testing.assert_allclose(s, p[:, 1:].sum(1), atol=1e-5)
