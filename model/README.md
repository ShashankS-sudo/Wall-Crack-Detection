# Model Module (Deferred)

Per project scope for the current phase, no AI/ML or deep learning model is implemented here.
Traditional digital image processing (`image_processing/crack_detector.py`) currently fulfills the `predict(image) -> segmentation_mask` contract.

When AI/ML integration is requested later, the custom PyTorch U-Net (`unet.py`, `losses.py`) will be placed here and wired into the same `predict(image)` contract.
