import numpy as np

from imonet.cube import HELD_OUT, NORMAL
from imonet.evaluate import DENSITIES, density_name
from imonet.export import network_file

from test_data import synthetic_cube


def test_network_file_holds_every_density(tmp_path):
    cube = synthetic_cube()
    path = network_file(cube, tmp_path)
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(z["lat"], cube.lat) and np.array_equal(z["lon"], cube.lon)
        assert np.array_equal(z["normal"], cube.stations(NORMAL))
        assert np.array_equal(z["held_out"], cube.stations(HELD_OUT))
        normal = set(z["normal"].tolist())
        for d in DENSITIES:
            net, nn = z[f"net_{density_name(d)}"], z[f"nn_{density_name(d)}"]
            assert set(net.tolist()) <= normal
            assert len(nn) == len(net)
        assert np.array_equal(z["net_full"], z["normal"])
        assert np.allclose(z["nn_full"], 5.0, atol=0.1)          # the grid's spacing
    assert not list(tmp_path.glob("*.tmp*"))
