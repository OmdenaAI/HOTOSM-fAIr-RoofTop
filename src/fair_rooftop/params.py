"""Fixed values shared by training and serving (design doc §4 and §5)."""

CLASSES = ("metal", "concrete", "tiles", "thatch", "sheeting", "other")  # index = label
UNKNOWN = -1  # roof_material of a building without an answer; never a label
ZOOMS = (19, 20)  # training
SERVE_ZOOMS = (18, 19, 20)  # serving also takes 18, with a warning: fAIr's CI tests run on it

# crop window: a square of SCALE x the roof's longest side, at least MIN_SIDE_M ground metres
MIN_SIDE_M = 24.0
MAX_SIDE_M = 500  # a polygon with a longer side is an outline of an area, not a building
SCALE = 1.6
MIN_COVER = 0.9  # share of the roof that must have imagery

CONFIDENCE_THRESHOLD = 0.5  # serving default, chosen on base/val for base-v2 (experiments/threshold.py)

INPUT_SIZE = 224
PATCH = 14
GRID = INPUT_SIZE // PATCH  # 16
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
