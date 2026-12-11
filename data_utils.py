from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


# Define the provisional correspondence between anatomical
# viewing planes and the original 3D array axes.
PLANE_AXES = {
    "axial": 2,
    "sagittal": 0,
    "coronal": 1
}

# Define the target input dimensions for each U-Net.
# These dimensions accommodate the dataset without resizing.
TARGET_SHAPES = {
    "axial": (128, 128),
    "sagittal": (128, 144)
}


def extract_plane_slice(volume, plane, slice_index):
    """
    Extract a 2D slice from a 3D CBCT volume.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D image or segmentation volume.
    plane : str
        Viewing plane: axial, sagittal, or coronal.
    slice_index : int
        Position of the requested slice.

    Returns
    -------
    np.ndarray
        Extracted 2D slice.
    """

    # Verify that the requested viewing plane is supported.
    if plane not in PLANE_AXES:
        raise ValueError(f"Unsupported plane: {plane}")

    # Identify the array axis corresponding to the plane.
    axis = PLANE_AXES[plane]

    # Verify that the requested slice index is valid.
    if not 0 <= slice_index < volume.shape[axis]:
        raise IndexError(
            f"Slice index {slice_index} is outside axis {axis}."
        )

    # Extract the requested 2D slice.
    return np.take(
        volume,
        indices=slice_index,
        axis=axis
    )


def pad_slice(slice_2d, target_shape, padding_value=0):
    """
    Pad a 2D image or segmentation slice to a target shape.

    Padding is distributed approximately equally between
    opposite sides of the image.

    Parameters
    ----------
    slice_2d : np.ndarray
        Original 2D image or segmentation slice.
    target_shape : tuple
        Required output dimensions (height, width).
    padding_value : int or float
        Value assigned to padded pixels.

    Returns
    -------
    padded_slice : np.ndarray
        Padded 2D array.
    padding : tuple
        Padding applied as ((top, bottom), (left, right)).
    """

    # Verify that the input is two-dimensional.
    if slice_2d.ndim != 2:
        raise ValueError("Input must be a 2D array.")

    # Retrieve the original and target dimensions.
    original_height, original_width = slice_2d.shape
    target_height, target_width = target_shape

    # Ensure that the target dimensions are large enough.
    if (
        original_height > target_height
        or original_width > target_width
    ):
        raise ValueError(
            f"Input shape {slice_2d.shape} exceeds "
            f"target shape {target_shape}."
        )

    # Calculate the total padding required.
    height_padding = target_height - original_height
    width_padding = target_width - original_width

    # Distribute padding between opposite sides.
    pad_top = height_padding // 2
    pad_bottom = height_padding - pad_top

    pad_left = width_padding // 2
    pad_right = width_padding - pad_left

    # Store the padding information for reconstruction.
    padding = (
        (pad_top, pad_bottom),
        (pad_left, pad_right)
    )

    # Apply constant-value padding.
    padded_slice = np.pad(
        slice_2d,
        pad_width=padding,
        mode="constant",
        constant_values=padding_value
    )

    return padded_slice, padding


def remove_padding(padded_slice, padding):
    """
    Remove previously applied spatial padding.

    Supports 2D arrays and arrays with additional leading
    dimensions, such as class-probability predictions
    with shape (C, H, W).

    Parameters
    ----------
    padded_slice : np.ndarray
        Padded image, segmentation, or prediction array.
    padding : tuple
        Original padding configuration.

    Returns
    -------
    np.ndarray
        Array restored to its original spatial dimensions.
    """

    # Retrieve the padding applied along both dimensions.
    (top, bottom), (left, right) = padding

    # Calculate the boundaries of the original image.
    height_end = padded_slice.shape[-2] - bottom
    width_end = padded_slice.shape[-1] - right

    # Remove the padding while preserving leading dimensions.
    restored_slice = padded_slice[
        ...,
        top:height_end,
        left:width_end
    ]

    return restored_slice


class AnkleSliceDataset(Dataset):
    """
    PyTorch Dataset for extracting axial or sagittal
    CBCT slices from processed 3D ankle volumes.

    Each sample contains:
        - Normalized image tensor: float32, (1, H, W)
        - Segmentation tensor: int64, (H, W)
        - Original scan ID and slice index
        - Original slice dimensions
        - Padding information for reconstruction

    A small cache is used to reduce repeated disk access.
    """

    def __init__(self, slice_index_df, plane, cache_size=2):

        # Verify that the selected viewing plane is supported.
        if plane not in TARGET_SHAPES:
            raise ValueError(
                f"Unsupported viewing plane: {plane}"
            )

        # Store the slice metadata and reset its row indices.
        self.slice_index_df = (
            slice_index_df.reset_index(drop=True)
        )

        # Store the selected plane and target dimensions.
        self.plane = plane
        self.target_shape = TARGET_SHAPES[plane]

        # Configure the number of volumes retained in memory.
        if cache_size < 0:
            raise ValueError("Cache size cannot be negative.")

        self.cache_size = cache_size
        self.cache = OrderedDict()

    def __len__(self):
        """Return the number of indexed 2D slices."""
        return len(self.slice_index_df)

    def _load_volume(self, file_path):
        """
        Load a processed 3D image and segmentation from
        disk or retrieve them from the in-memory cache.
        """

        # Reuse the volume if it is already cached.
        if file_path in self.cache:

            self.cache.move_to_end(file_path)

            return self.cache[file_path]

        # Load the normalized image and segmentation mask.
        with np.load(file_path, allow_pickle=False) as data:

            image = data["image"]
            mask = data["mask"]

        # Cache recently accessed volumes when enabled.
        if self.cache_size > 0:

            self.cache[file_path] = (image, mask)

            # Remove the least recently used volume
            # when the cache exceeds its maximum size.
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

        return image, mask

    def __getitem__(self, index):
        """
        Retrieve one padded image and segmentation pair
        along with its original spatial information.
        """

        # Retrieve the metadata for the requested slice.
        row = self.slice_index_df.iloc[index]

        scan_id = int(row["scan_id"])
        slice_index = int(row["slice_index"])
        file_path = str(row["file_path"])

        # Load the corresponding processed 3D volume.
        image_volume, mask_volume = self._load_volume(
            file_path
        )

        # Extract matching 2D image and segmentation slices.
        image_slice = extract_plane_slice(
            image_volume,
            self.plane,
            slice_index
        )

        mask_slice = extract_plane_slice(
            mask_volume,
            self.plane,
            slice_index
        )

        # Record the original slice dimensions.
        original_shape = tuple(image_slice.shape)

        # Pad the image to the required model input dimensions.
        padded_image, image_padding = pad_slice(
            image_slice,
            self.target_shape,
            padding_value=0
        )

        # Apply the same padding to the segmentation mask.
        padded_mask, mask_padding = pad_slice(
            mask_slice,
            self.target_shape,
            padding_value=0
        )

        # Verify that image and segmentation padding match.
        assert image_padding == mask_padding

        # Convert the image to a contiguous float32 tensor
        # and add the required input-channel dimension.
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(
                padded_image,
                dtype=np.float32
            )
        ).unsqueeze(0)

        # Convert the segmentation to integer class labels
        # for multi-class segmentation loss functions.
        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(
                padded_mask,
                dtype=np.int64
            )
        )

        # Return the tensors and reconstruction metadata.
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "scan_id": scan_id,
            "slice_index": slice_index,
            "original_shape": np.array(
                original_shape,
                dtype=np.int64
            ),
            "padding": np.array(
                image_padding,
                dtype=np.int64
            )
        }


def create_foreground_sampler(
    slice_index_df,
    background_weight=1.0,
    foreground_weight=2.0,
    fibula_weight=4.0,
    random_seed=42
):
    """
    Create a weighted random sampler for training slices.

    The sampler increases the probability of selecting
    slices containing anatomical foreground, particularly
    the fibula.

    Parameters
    ----------
    slice_index_df : pd.DataFrame
        Slice metadata containing foreground indicators.
    background_weight : float
        Sampling weight for background-only slices.
    foreground_weight : float
        Sampling weight for slices containing any bone.
    fibula_weight : float
        Sampling weight for fibula-containing slices.
    random_seed : int
        Fixed random seed for reproducibility.

    Returns
    -------
    WeightedRandomSampler
        Sampler configured for weighted sampling
        with replacement.
    """

    # Verify that the slice metadata contains the
    # required foreground indicators.
    required_columns = {
        "has_foreground",
        "has_fibula"
    }

    if not required_columns.issubset(
        slice_index_df.columns
    ):
        raise ValueError(
            "Slice index is missing required columns."
        )

    # Verify that all sampling weights are positive.
    if min(
        background_weight,
        foreground_weight,
        fibula_weight
    ) <= 0:
        raise ValueError(
            "Sampling weights must be positive."
        )

    # Initialize every slice with the background weight.
    weights = np.full(
        len(slice_index_df),
        background_weight,
        dtype=np.float64
    )

    # Increase the weight of slices containing anatomy.
    foreground = slice_index_df[
        "has_foreground"
    ].to_numpy(dtype=bool)

    weights[foreground] = foreground_weight

    # Assign the highest weight to fibula-containing slices.
    fibula = slice_index_df[
        "has_fibula"
    ].to_numpy(dtype=bool)

    weights[fibula] = fibula_weight

    # Convert the weights to a PyTorch tensor.
    weights_tensor = torch.as_tensor(
        weights,
        dtype=torch.double
    )

    # Initialize a seeded random number generator.
    generator = torch.Generator()
    generator.manual_seed(random_seed)

    # Create the training sampler with replacement.
    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=len(weights_tensor),
        replacement=True,
        generator=generator
    )

    return sampler