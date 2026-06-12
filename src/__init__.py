"""
Workshop helper package.

Typical notebook imports:

    from src import (
        set_seed, print_environment_report,
        load_toy_dataset, load_sacramento_dataset,
        toy_response, TOY_PARAM_NAMES, TOY_LOWER, TOY_UPPER,
        fit_pce_surrogate, fit_gp_surrogate,
        validation_metrics, pretty_metrics,
        pce_sobol_indices, mc_sobol_indices, sobol_dataframe,
    )
    from src import plotting_tools as plot
"""

from .workshop_utils import (
    set_seed,
    in_colab,
    have_pyapprox,
    environment_report,
    print_environment_report,
    status,
    require_files,
)

from .toy_models import (
    toy_response,
    sample_toy_inputs,
    make_toy_dataset,
    reference_sobol_indices,
    TOY_PARAM_NAMES,
    TOY_LOWER,
    TOY_UPPER,
)

from .wq_models import (
    wq_concentration_series,
    wq_exceedance_qoi,
    make_wq_dataset,
    wq_parameter_table,
    WQ_PARAM_NAMES,
    WQ_PARAM_INFO,
    WQ_LOWER,
    WQ_UPPER,
)

from .data_loading import (
    load_toy_dataset,
    load_sacramento_dataset,
    load_sacramento_design,
    sacramento_bounds,
    sacramento_parameter_table,
    save_cache,
    load_cache,
    SAC_PARAMETERS,
    SAC_PARAM_NAMES,
    SAC_PARAM_INFO,
    SAC_PLAIN_SIZES,
    SAC_DECADES,
    DATA_DIR,
    SAC_DIR,
    CACHE_DIR,
)

from .surrogate_tools import (
    Surrogate,
    fit_pce_surrogate,
    fit_gp_surrogate,
    validation_metrics,
    pretty_metrics,
    pyapprox_available,
    learning_curve,
    degree_sweep,
)

from .sensitivity_tools import (
    pce_sobol_indices,
    mc_sobol_indices,
    sobol_dataframe,
    bootstrap_sobol,
)

from . import plotting_tools  # noqa: F401
