""" AD model configuration for algorithm parameters """

import numpy as np

# Configuration below defines AD model search parameter space.
ad_config = {

    # --------------------------------------------------
    # Thesis Models
    # --------------------------------------------------

    "pwwl_lstm": {
        "search_param": "threshold",
        "threshold": [0.99, 0.995, 0.997, 0.999, 0.9995, 0.9997, 0.9999],
        "epochs": [10],
        "batch_size": [32],
        "history": [30],
        "units": [64],
        "layers": [2],
    },
    "pwwl_cnn": {
        "search_param": "threshold",
        "threshold": [0.99, 0.995, 0.997, 0.999, 0.9995, 0.9997, 0.9999],
        "epochs": [10],
        "batch_size": [32],
        "history": [30],
        "units": [64],
        "layers": [2],
    },
    "pwwl_gru": {
        "search_param": "threshold",
        "threshold": [0.99, 0.995, 0.997, 0.999, 0.9995, 0.9997, 0.9999],
        "epochs": [10],
        "batch_size": [32],
        "history": [30],
        "units": [64],
        "layers": [2],
    },


    # --------------------------------------------------
    # SciKit-Learn Models
    # --------------------------------------------------
    "skl_dbscan": {
        "search_param": "eps",
        "eps": list(np.linspace(0.001, 1.3, 100).round(4)),
        "samples": list(range(7, 10, 1))
    },
    "skl_svm": {
        "search_param": "threshold",
        "threshold": list(np.linspace(0, 1, 100).round(4)),
        "kernel": ["linear"],
        # Optimal kernel is gaussian however due to performance it is changed
        # to linear due to performance
        "C": [0.001],
        "epsilon": [3],
        "degree": [2],
        "gamma": ["auto"],
        "nu": [0.3]
    },
    "skl_sgd": {
        "search_param": "threshold",
        "threshold": list(np.linspace(-0.8, 0.2, 81).round(4)),
        "loss": ["squared_error"],
        "penalty": ["l1", "l2"],
        "max_iter": [600, 900],
        "tol": [1e-3, 1e-4],
    },
    "skl_kmeans": {
        "search_param": "threshold",
        "threshold": list(np.linspace(0.01, 1, 200).round(4)),
        "n_clusters": [2],
        "random_state": [[0, 1]],
    },

    "pytorch_autoencoder": {
        "search_param": "threshold",
        "threshold": list(np.linspace(0.01, 5000, 200).round(4)),
        "lr": [0.1],
    },

    # --------------------------------------------------
    # ADEF Custom Models
    # --------------------------------------------------
    # Optimized - AUC: 0.85 - 0.95
    "thb": {
        "search_param": "threshold",
        "threshold": [
            float(f"{x:.4f}")
            for x in list(np.linspace(0, 150, 100))
        ],
    }
}
