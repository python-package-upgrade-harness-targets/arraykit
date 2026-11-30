import numpy as np


def _get_feature_index(feature, feature_names):
    if isinstance(feature, str):
        if feature not in feature_names:
            raise ValueError(f"Feature {feature!r} not in feature_names")
        return feature_names.index(feature)
    return feature


def categorical_mask(features_indices, n_features, feature_names, categorical_features=None):
    """Whether each selected feature is categorical.

    categorical_features is a boolean mask, a list of indices, or a list of feature names.
    """
    if categorical_features is None:
        is_categorical = [False] * len(features_indices)
    else:
        categorical_features = np.array(categorical_features, copy=False)
        if categorical_features.dtype.kind == "b":
            # categorical features provided as a list of boolean
            if categorical_features.size != n_features:
                raise ValueError(
                    "When `categorical_features` is a boolean array-like, "
                    "the array should be of shape (n_features,). Got "
                    f"{categorical_features.size} elements while `X` contains "
                    f"{n_features} features."
                )
            is_categorical = [categorical_features[idx] for idx in features_indices]
        elif categorical_features.dtype.kind in ("i", "O", "U"):
            # categorical features provided as a list of indices or feature names
            categorical_features_idx = [
                _get_feature_index(cat, feature_names=feature_names)
                for cat in categorical_features
            ]
            is_categorical = [
                idx in categorical_features_idx for idx in features_indices
            ]
        else:
            raise ValueError(
                "Expected `categorical_features` to be an array-like of boolean,"
                f" integer, or string. Got {categorical_features.dtype} instead."
            )
    return is_categorical
