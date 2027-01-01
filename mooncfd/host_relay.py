"""多设备入口，参数同 launcher，跨设备的交换包经主机内存中转。"""

import sys

import numpy as np

from . import backend as runtime_backend
from . import launcher


class _Relay:
    packets = 0

    def __call__(self, src, dst):
        import jax

        host = tuple(np.array(x, copy=True, order="C") for x in jax.device_get(src))
        out = jax.block_until_ready(jax.device_put(host, dst, may_alias=False))
        self.packets += len(out)
        return out


def main(argv=None):
    relay = _Relay()
    token = runtime_backend.packet_transfer.set(relay)
    try:
        return launcher.main(argv)
    finally:
        runtime_backend.packet_transfer.reset(token)
        print("host relay packets", relay.packets, file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
