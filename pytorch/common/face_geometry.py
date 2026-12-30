import numpy as np

# Mouth width/opening, eyelids, brow spacing/height and nose-to-mouth distances.
PAIRS = np.array([(48, 54), (62, 66), (61, 67), (63, 65), (51, 57),
                  (37, 41), (38, 40), (43, 47), (44, 46), (21, 22),
                  (19, 37), (24, 44), (30, 48), (30, 54), (33, 51)])


def frame_geometry(points):
    eyes = points[:, 42:48].mean(1) - points[:, 36:42].mean(1)
    scale = np.linalg.norm(eyes, axis=1, keepdims=True)
    if np.any(scale < 1e-6):
        raise ValueError("Coincident eye centers")
    distances = np.linalg.norm(points[:, PAIRS[:, 0]] - points[:, PAIRS[:, 1]], axis=2)
    # Project mouth corners onto the vertical axis relative to the eye line.
    vertical = np.column_stack((-eyes[:, 1], eyes[:, 0])) / scale
    corners = points[:, [48, 54]] - points[:, [62, 66]].mean(1, keepdims=True)
    heights = np.einsum("nij,nj->ni", corners, vertical)
    geometry = np.column_stack((distances, heights)) / scale
    return geometry
