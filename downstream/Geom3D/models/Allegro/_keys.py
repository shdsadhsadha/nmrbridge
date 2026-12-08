"""Keys file to overcome TorchScript constants bug."""

import sys

if sys.version_info[1] >= 8:
    from typing import Final
else:
    from typing_extensions import Final

from Geom3D.models.NequIP.data import register_fields

NMRBridgeE_ENERGY: Final[str] = "edge_energy"
NMRBridgeE_FEATURES: Final[str] = "edge_features"


register_fields(edge_fields=[NMRBridgeE_ENERGY, NMRBridgeE_FEATURES])
