from __future__ import annotations

from .enclosure import build_asset as build_enclosure_asset
from .farm_building import build_assets as build_farm_building_assets
from .fence import build_asset as build_fence_asset
from .hut import build_asset as build_hut_asset
from .tower import build_asset as build_tower_asset
from .tree import build_assets as build_tree_assets


def build_registered_assets():
    assets = [
        build_tower_asset(),
        build_fence_asset(),
        build_enclosure_asset(),
        build_hut_asset(),
    ]
    assets.extend(build_farm_building_assets())
    assets.extend(build_tree_assets())
    return tuple(assets)
