# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
SAC-SMA + Snow-17 Hydrological Model — SYMFLUENCE Plugin.

A native NumPy/JAX implementation of the NWS operational standard:
- Snow-17: Anderson (1973, 2006) temperature-index snow model
- SAC-SMA: Burnash (1995) Sacramento Soil Moisture Accounting model

26 calibration parameters providing a dual-layer tension/free water
conceptual model, bridging complexity between GR4J (4-6 params) and
distributed models.

Dual-backend: all branching uses xp.where() for JAX differentiability.
Snow-17 definitions imported from the standalone ``jsnow17`` package.

Usage:
    from jsacsma.model import simulate
    flow, final_state = simulate(precip, temp, pet, start_date='2004-01-01')

References:
    Anderson, E.A. (2006). Snow Accumulation and Ablation Model - SNOW-17.
    Burnash, R.J.C. (1995). The NWS River Forecast System - Catchment Modeling.
"""

__version__ = "0.3.0"

from typing import TYPE_CHECKING

# Lazy import mapping
_LAZY_IMPORTS = {
    # Configuration
    'SacSmaConfig': ('.config', 'SacSmaConfig'),
    'SacSmaConfigAdapter': ('.config', 'SacSmaConfigAdapter'),

    # Main components
    'SacSmaPreProcessor': ('.preprocessor', 'SacSmaPreProcessor'),
    'SacSmaRunner': ('.runner', 'SacSmaRunner'),
    'SacSmaPostProcessor': ('.postprocessor', 'SacSmaPostProcessor'),
    'SacSmaResultExtractor': ('.extractor', 'SacSmaResultExtractor'),

    # Parameters
    'PARAM_BOUNDS': ('.parameters', 'PARAM_BOUNDS'),
    'DEFAULT_PARAMS': ('.parameters', 'DEFAULT_PARAMS'),
    'SACSMA_PARAM_NAMES': ('.parameters', 'SACSMA_PARAM_NAMES'),
    'Snow17Parameters': ('.parameters', 'Snow17Parameters'),
    'SacSmaParameters': ('.parameters', 'SacSmaParameters'),
    'split_params': ('.parameters', 'split_params'),

    # Core model
    'compiled_simulator': ('.cryosphere', 'compiled_simulator'),
    'CryosphereConfig': ('.cryosphere', 'CryosphereConfig'),
    'simulate_cryosphere': ('.cryosphere', 'simulate_cryosphere'),
    'simulate': ('.model', 'simulate'),
    'jit_simulate': ('.model', 'jit_simulate'),
    'SacSmaSnow17State': ('.model', 'SacSmaSnow17State'),

    # Snow-17 (from standalone package)
    'Snow17State': ('jsnow17.parameters', 'Snow17State'),
    'Snow17Params': ('jsnow17.parameters', 'Snow17Params'),
    'snow17_step': ('jsnow17.model', 'snow17_step'),
    'snow17_simulate': ('jsnow17.model', 'snow17_simulate'),

    # SAC-SMA core
    'SacSmaState': ('.sacsma', 'SacSmaState'),
    'sacsma_step': ('.sacsma', 'sacsma_step'),
    'sacsma_simulate': ('.sacsma', 'sacsma_simulate'),
    'sacsma_simulate_jax': ('.sacsma', 'sacsma_simulate_jax'),
    'sacsma_simulate_numpy': ('.sacsma', 'sacsma_simulate_numpy'),
    'HAS_JAX': ('.sacsma', 'HAS_JAX'),

    # Calibration
    'SacSmaWorker': ('.calibration', 'SacSmaWorker'),
    'SacSmaParameterManager': ('.calibration', 'SacSmaParameterManager'),
    'SacSmaModelOptimizer': ('.calibration', 'SacSmaModelOptimizer'),

    # Forcing adapter
    'SacSmaForcingAdapter': ('.forcing_adapter', 'SacSmaForcingAdapter'),
}


def __getattr__(name: str):
    """Lazy import handler for SAC-SMA module components."""
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        from importlib import import_module
        if module_path.startswith('.'):
            module = import_module(module_path, package=__name__)
        else:
            module = import_module(module_path)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(_LAZY_IMPORTS.keys()) + ['register']


def register() -> None:
    """Register SAC-SMA components with symfluence plugin registry.

    Only the config adapter is imported here: it is light, and model_manifest
    derives the config schema from it. Every other component is registered by
    dotted path and imported on first lookup, so plugin discovery during
    ``import symfluence`` does not load the calibration stack or JAX.
    """
    from symfluence.core.registries import R
    from symfluence.core.registry import model_manifest

    from .config import SacSmaConfigAdapter

    model_manifest("SACSMA", config_adapter=SacSmaConfigAdapter)

    pkg = __name__
    R.preprocessors.add_lazy("SACSMA", f"{pkg}.preprocessor.SacSmaPreProcessor")
    R.runners.add_lazy("SACSMA", f"{pkg}.runner.SacSmaRunner", runner_method='run_sacsma')
    R.postprocessors.add_lazy("SACSMA", f"{pkg}.postprocessor.SacSmaPostProcessor")
    R.result_extractors.add_lazy("SACSMA", f"{pkg}.extractor.SacSmaResultExtractor")
    R.forcing_adapters.add_lazy("SACSMA", f"{pkg}.forcing_adapter.SacSmaForcingAdapter")
    R.optimizers.add_lazy("SACSMA", f"{pkg}.calibration.optimizer.SacSmaModelOptimizer")
    R.workers.add_lazy("SACSMA", f"{pkg}.calibration.worker.SacSmaWorker")
    R.parameter_managers.add_lazy("SACSMA", f"{pkg}.calibration.parameter_manager.SacSmaParameterManager")


if TYPE_CHECKING:
    from jsnow17.model import snow17_simulate, snow17_step
    from jsnow17.parameters import Snow17Params, Snow17State

    from .calibration import SacSmaModelOptimizer, SacSmaParameterManager, SacSmaWorker
    from .config import SacSmaConfig, SacSmaConfigAdapter
    from .extractor import SacSmaResultExtractor
    from .forcing_adapter import SacSmaForcingAdapter
    from .model import SacSmaSnow17State, jit_simulate, simulate
    from .parameters import (
        DEFAULT_PARAMS,
        PARAM_BOUNDS,
        SACSMA_PARAM_NAMES,
        SacSmaParameters,
        Snow17Parameters,
        split_params,
    )
    from .postprocessor import SacSmaPostProcessor
    from .preprocessor import SacSmaPreProcessor
    from .runner import SacSmaRunner
    from .sacsma import (
        HAS_JAX,
        SacSmaState,
        sacsma_simulate,
        sacsma_simulate_jax,
        sacsma_simulate_numpy,
        sacsma_step,
    )


__all__ = [
    'CryosphereConfig', 'simulate_cryosphere', 'compiled_simulator',
    'SacSmaConfig', 'SacSmaConfigAdapter',
    'SacSmaPreProcessor', 'SacSmaRunner', 'SacSmaPostProcessor', 'SacSmaResultExtractor',
    'PARAM_BOUNDS', 'DEFAULT_PARAMS', 'SACSMA_PARAM_NAMES',
    'Snow17Parameters', 'SacSmaParameters', 'split_params',
    'simulate', 'jit_simulate', 'SacSmaSnow17State',
    'Snow17State', 'Snow17Params', 'snow17_step', 'snow17_simulate',
    'SacSmaState', 'sacsma_step', 'sacsma_simulate',
    'sacsma_simulate_jax', 'sacsma_simulate_numpy', 'HAS_JAX',
    'SacSmaWorker', 'SacSmaParameterManager', 'SacSmaModelOptimizer',
    'SacSmaForcingAdapter',
    'register',
]
