"""From the article https://www.johnmota.com/blogs/resnet-50-vs-vision-transformer-tested"""
# Swap in your own results: one entry per photo.
right = [True, True, False, True]
confidence = [0.42, 0.38, 0.31, 0.45]

import numpy as np

# right: True or False for each photo.  confidence: the top score for each photo.
print("accuracy          ", np.mean(right))
print("average confidence", np.mean(confidence))
