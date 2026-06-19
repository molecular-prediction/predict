from typing import Dict, List

from gnr_types import BenzeneHex


class RibbonGeometry:
    """Geometry adapter for interpreting cut-path movement in a ribbon."""

    edge_type = "generic"

    def __init__(self, hexes: List[BenzeneHex]):
        self.hexes = hexes
        rows = [h.row for h in hexes]
        self.top_row = min(rows) if rows else 0
        self.bottom_row = max(rows) if rows else 0
        self.row_bounds = self._build_row_bounds(hexes)

    @staticmethod
    def _build_row_bounds(hexes: List[BenzeneHex]) -> Dict[int, Dict[str, int]]:
        row_bounds: Dict[int, Dict[str, int]] = {}
        for h in hexes:
            if h.row not in row_bounds:
                row_bounds[h.row] = {"min": h.relative_col, "max": h.relative_col}
            else:
                row_bounds[h.row]["min"] = min(row_bounds[h.row]["min"], h.relative_col)
                row_bounds[h.row]["max"] = max(row_bounds[h.row]["max"], h.relative_col)
        return row_bounds

    def start_hexes(self) -> List[BenzeneHex]:
        return [h for h in self.hexes if h.row == self.top_row]

    def reached_end(self, h: BenzeneHex) -> bool:
        return h.row == self.bottom_row

    def is_period_move(self, curr: BenzeneHex, neighbor: BenzeneHex) -> bool:
        return curr.row == neighbor.row

    def is_lateral_edge_hex(self, h: BenzeneHex) -> bool:
        bounds = self.row_bounds.get(h.row)
        if not bounds:
            return False
        return h.relative_col == bounds["min"] or h.relative_col == bounds["max"]

    def period_move_allowed(self, curr: BenzeneHex, neighbor: BenzeneHex) -> bool:
        if curr.row == self.top_row or curr.row == self.bottom_row:
            return False
        if self.is_lateral_edge_hex(curr) or self.is_lateral_edge_hex(neighbor):
            return False
        return True


class ZigzagGeometry(RibbonGeometry):
    edge_type = "zigzag"


class ArmchairGeometry(RibbonGeometry):
    edge_type = "armchair"


def get_ribbon_geometry(edge_type: str, hexes: List[BenzeneHex]) -> RibbonGeometry:
    if edge_type == "armchair":
        return ArmchairGeometry(hexes)
    return ZigzagGeometry(hexes)
