"""Fixed values shared by training and serving (design doc §4 and §5)."""

CLASSES = ("metal", "concrete", "tiles", "thatch", "sheeting", "other")  # index = label
NO_DATA = "no_data"
ZOOMS = (19, 20)

# crop window: a square of SCALE x the roof's longest side, at least MIN_SIDE_M ground metres
MIN_SIDE_M = 24.0
SCALE = 1.6
MIN_COVER = 0.9  # share of the roof that must have imagery

INPUT_SIZE = 224
PATCH = 14
GRID = INPUT_SIZE // PATCH  # 16
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
