import numpy as np

def _entropy(counts: np.ndarray) -> float:
    """Shannon entropy given class counts (helper)."""
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
   
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))

def get_entropy_of_dataset(data: np.ndarray) -> float:
    """
    Compute entropy of the whole dataset using ONLY the last column as target.
    Works for any categorical labels (strings/ints).
    """
    if data.size == 0:
        return 0.0
    y = data[:, -1]
    _, counts = np.unique(y, return_counts=True)
    return _entropy(counts)

def get_avg_info_of_attribute(data: np.ndarray, attribute: int) -> float:
    """
    Average entropy after splitting on a given attribute (by its unique values).
    Attribute index refers to a feature column (NOT the last target column).
    """
    n = data.shape[0]
    if n == 0:
        return 0.0

    values, counts = np.unique(data[:, attribute], return_counts=True)
    avg_info = 0.0
    for v, c in zip(values, counts):
        subset = data[data[:, attribute] == v]
      
        _, sub_counts = np.unique(subset[:, -1], return_counts=True)
        avg_info += (c / n) * _entropy(sub_counts)
    return float(avg_info)

def get_information_gain(data: np.ndarray, attribute: int) -> float:
    """
    Information Gain = Entropy(dataset) - AvgInfo(attribute).
    """
    base = get_entropy_of_dataset(data)
    cond = get_avg_info_of_attribute(data, attribute)
    return float(round(base - cond, 6))  

def get_selected_attribute(data: np.ndarray):
    """
    Return (information_gains_dict, selected_attribute_index).
    - information_gains_dict: {attr_index: information_gain}
    - selected_attribute_index: index of attribute with max IG
      (ties broken by choosing the smallest index deterministically).
    """
    n_attrs = data.shape[1] - 1 
    gains = {}
    max_gain = None
    for i in range(n_attrs):
        ig = get_information_gain(data, i)
        gains[i] = ig
        if (max_gain is None) or (ig > max_gain):
            max_gain = ig

    
    best_attrs = [i for i, g in gains.items() if g == max_gain]
    selected = int(min(best_attrs)) if best_attrs else 0
    return gains, selected
