"""End-to-end supervised and teacher-assisted FastConformer depth comparison."""

DEPTHS = (16, 12, 8, 6)
# Each tap is the output of a completed block. Only phase zero enters the slow path.
LAYOUT = {
    16: (6, (8, 11, 14, 16)),
    12: (4, (6, 8, 10, 12)),
    8: (3, (4, 5, 7, 8)),
    6: (2, (3, 4, 5, 6)),
}
SNAPS = (8, 12)
SEED = 43117
