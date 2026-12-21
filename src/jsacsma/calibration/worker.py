# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
SAC-SMA Calibration Worker.

Worker implementation for SAC-SMA + Snow-17 model optimization.
Uses InMemoryModelWorker base class for common functionality.
"""

import logging
import os
import random
import signal
import sys
import time
import traceback
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from symfluence.core.constants import ModelDefaults
from symfluence.core.mixins.project import resolve_data_subdir
from symfluence.core.calibration.workers.base_worker import WorkerTask
from symfluence.core.calibration.workers.inmemory_worker import HAS_JAX, InMemoryModelWorker

# Lazy JAX import
if HAS_JAX:
    import jax
    import jax.numpy as jnp


def _ensure_x64() -> None:
    """Enable JAX float64 for the gradient/loss path.

    The coupled Snow-17 + SAC-SMA scan carries many states over thousands of
    daily steps, and in float32 the accumulated error shows up directly in the
    reported objective: on the P3 Bow-at-Banff ensemble, ADAM's reported best
    differed from the float64 metric recomputed at final evaluation by 5e-3,
    while every non-gradient algorithm — which scores through the numpy path —
    agreed to ~2e-6. The optimum itself was fine; the number printed for it was
    not.

    This must run at gradient-call time, NOT at import: sibling JAX model
    packages (e.g. jFUSE) globally disable x64 in their __init__, and import
    order is not guaranteed, so an import-time setting here can be overridden.
    The flag is global JAX config; enabling it is idempotent and keeps the
    finite-difference and native-AD paths at the same precision. Mirrors
    jTOPMODEL, whose residual is ~4e-09.
    """
    if HAS_JAX and not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)


def _calibration_slice(worker):
    """Calibration-period slice, tolerating symfluence releases without it.

    ``InMemoryModelWorker.get_calibration_slice()`` is the shared
    implementation and is used whenever it is available. Releases at or
    below symfluence 0.9.2 predate it, and this package must not quietly
    fall back to scoring the whole post-warmup record there — losing the
    calibration window is exactly the bug this guards against.

    Args:
        worker: The in-memory worker whose config and time index to read.

    Returns:
        ``(start, end)`` within the post-warmup arrays, or None when no
        calibration period is configured or it does not overlap the record.
    """
    shared = getattr(worker, "get_calibration_slice", None)
    if callable(shared):
        return shared()

    cal_period = worker._cfg(
        "CALIBRATION_PERIOD", worker._cfg("EXPERIMENT_CALIBRATION_PERIOD", "")
    )
    if not cal_period or getattr(worker, "_time_index", None) is None:
        return None
    try:
        dates = [d.strip() for d in str(cal_period).split(",")]
        if len(dates) < 2:
            return None
        start_date = pd.Timestamp(dates[0])
        end_date = pd.Timestamp(dates[1])

        steps_fn = getattr(worker, "warmup_steps", None)
        steps = steps_fn() if callable(steps_fn) else worker.warmup_days

        after_warmup = worker._time_index[steps:]
        if not isinstance(after_warmup, pd.DatetimeIndex):
            after_warmup = pd.DatetimeIndex(after_warmup)

        mask = (after_warmup >= start_date) & (after_warmup <= end_date)
        hits = np.where(mask)[0]
        if len(hits) == 0:
            return None
        return int(hits[0]), int(hits[-1] + 1)
    except (ValueError, TypeError):
        return None


class SacSmaWorker(InMemoryModelWorker):
    """Worker for SAC-SMA + Snow-17 model calibration.

    Supports:
    - Standard evolutionary optimization (evaluate -> apply -> run -> metrics)
    - Gradient-based optimization with JAX autodiff
    - Efficient in-memory simulation (no file I/O during calibration)
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        logger: Optional[logging.Logger] = None
    ):
        super().__init__(config, logger)
        self._simulate_fn = None
        self._use_jax = HAS_JAX

        # Configuration
        self.latitude = 45.0
        self.si = 100.0
        self.snow_module = 'snow17'
        # Model timestep (hours). Defaults to daily (24) so SAC-SMA aggregates
        # sub-daily forcing to a daily step — matching the other JAX models and
        # keeping the daily streamflow observations aligned to the simulation.
        # Set SACSMA_TIMESTEP_HOURS (or TIMESTEP_HOURS) < 24 to run sub-daily.
        self.timestep_hours = 24
        if config:
            self.latitude = float(config.get('SACSMA_LATITUDE', 45.0))
            self.si = float(config.get('SACSMA_SI', 100.0))
            self.snow_module = str(config.get('SACSMA_SNOW_MODULE', 'snow17'))
            self.timestep_hours = int(
                config.get('SACSMA_TIMESTEP_HOURS', config.get('TIMESTEP_HOURS', 24))
            )

    def _get_model_name(self) -> str:
        return 'SACSMA'

    def _get_forcing_subdir(self) -> str:
        return 'SACSMA_input'

    def _get_forcing_variable_map(self) -> Dict[str, str]:
        var_map = {
            'precip': 'pr',
            'pet': 'pet',
        }
        if self.snow_module == 'snow17':
            var_map['temp'] = 'temp'
        return var_map

    def _load_forcing(self, task=None) -> bool:
        """Load SAC-SMA forcing data."""
        if self._forcing is not None:
            return True

        try:
            import xarray as xr
        except ImportError:
            self.logger.error("xarray required for loading forcing")
            return False

        forcing_dir = self._get_forcing_dir(task)
        domain_name = self._get_config_value(lambda: self.config.domain.name, default='domain', dict_key='DOMAIN_NAME')
        var_map = self._get_forcing_variable_map()

        nc_patterns = [
            forcing_dir / f"{domain_name}_sacsma_forcing.nc",
            forcing_dir / f"{domain_name}_forcing.nc",
        ]

        for nc_file in nc_patterns:
            if nc_file.exists():
                try:
                    ds = xr.open_dataset(nc_file)
                    self._forcing = {}

                    for std_name, var_name in var_map.items():
                        if var_name in ds.variables:
                            self._forcing[std_name] = ds[var_name].values.flatten()
                        elif std_name in ds.variables:
                            self._forcing[std_name] = ds[std_name].values.flatten()

                    if 'time' in ds.coords:
                        self._time_index = pd.to_datetime(ds.time.values)

                    ds.close()

                    # Aggregate sub-daily forcing to the model timestep (daily by
                    # default). The forcing file may be hourly (native RDRS
                    # resolution); running the model at that resolution while the
                    # streamflow observations are daily leaves the obs 96% NaN
                    # once reindexed to the hourly grid. Precip/PET are summed
                    # (fluxes), temperature is averaged.
                    self._aggregate_forcing_to_timestep()

                    if len(self._forcing) >= 3:
                        self.logger.info(
                            f"Loaded SAC-SMA forcing from {nc_file.name}: "
                            f"{len(self._forcing['precip'])} timesteps"
                        )
                        return True
                except (OSError, RuntimeError, KeyError) as e:
                    self.logger.warning(f"Error loading {nc_file}: {e}")

        self.logger.error(f"No SAC-SMA forcing file found in {forcing_dir}")
        return False

    def _aggregate_forcing_to_timestep(self) -> None:
        """Resample loaded forcing to ``self.timestep_hours`` in place.

        No-op unless the forcing is finer than the target step. All variables
        are averaged over the interval: the RDRS precip/PET fields are mm/day
        *rates* (not per-step depths), so the interval mean is the daily value —
        this matches the model preprocessor's daily aggregation. Also rewrites
        ``self._time_index`` to the aggregated axis so observations align to it.
        """
        if self._time_index is None or len(self._time_index) < 2 or not self._forcing:
            return

        median_dt = pd.Series(self._time_index).diff().median()
        target = pd.Timedelta(hours=self.timestep_hours)
        if not (median_dt < target):
            return  # already at (or coarser than) the target step

        freq = 'D' if self.timestep_hours == 24 else f'{self.timestep_hours}h'
        df = pd.DataFrame(self._forcing, index=self._time_index)
        resampled = df.resample(freq).mean().dropna(how='all')

        self._forcing = {c: resampled[c].to_numpy() for c in resampled.columns}
        self._time_index = resampled.index
        self.logger.info(
            f"Aggregated SAC-SMA forcing from {median_dt} to {freq}: "
            f"{len(self._time_index)} timesteps"
        )

    def _load_observations(self, task=None) -> bool:
        """Load observations."""
        if self._observations is not None:
            return True

        from pathlib import Path

        domain_name = self._get_config_value(lambda: self.config.domain.name, default='domain', dict_key='DOMAIN_NAME')
        data_dir = Path(self._get_config_value(lambda: str(self.config.system.data_dir), default='.', dict_key='SYMFLUENCE_DATA_DIR'))
        project_dir = data_dir / f"domain_{domain_name}"

        obs_file = (resolve_data_subdir(project_dir, 'observations') / 'streamflow' / 'preprocessed' /
                    f"{domain_name}_streamflow_processed.csv")

        if obs_file.exists():
            try:
                obs_df = pd.read_csv(obs_file, index_col='datetime', parse_dates=True)
                if not isinstance(obs_df.index, pd.DatetimeIndex):
                    obs_df.index = pd.to_datetime(obs_df.index)

                obs_cms = obs_df.iloc[:, 0]

                # Resample to the model timestep (daily by default).
                freq = 'D' if self.timestep_hours == 24 else f'{self.timestep_hours}h'
                if len(obs_cms) > 1:
                    time_diff = obs_cms.index[1] - obs_cms.index[0]
                    if time_diff < pd.Timedelta(hours=self.timestep_hours):
                        obs_cms = obs_cms.resample(freq).mean().dropna()

                # Convert m³/s to mm/timestep (seconds per step / catchment area)
                area_km2 = self.get_catchment_area()
                seconds_per_step = self.timestep_hours * 3600.0
                conversion_factor = seconds_per_step / (area_km2 * 1e6 * 0.001)
                obs_mm = obs_cms * conversion_factor

                # Align with forcing time
                if self._time_index is not None:
                    obs_aligned = obs_mm.reindex(self._time_index)
                    self._observations = obs_aligned.values
                else:
                    self._observations = obs_mm.values

                return True
            except (FileNotFoundError, ValueError, KeyError) as e:
                self.logger.warning(f"Error loading observations: {e}")

        self.logger.warning("No observation file found for SAC-SMA")
        return False

    def _run_simulation(
        self,
        forcing: Dict[str, np.ndarray],
        params: Dict[str, float],
        **kwargs
    ) -> np.ndarray:
        """Run SAC-SMA + Snow-17 simulation.

        Returns runoff in mm/day.
        """
        if not self._ensure_simulate_fn():
            raise RuntimeError("SAC-SMA simulation function not available")

        precip = forcing['precip']
        temp = forcing['temp']
        pet = forcing['pet']

        # Create day_of_year from time index
        day_of_year = None
        if self._time_index is not None:
            day_of_year = self._time_index.dayofyear.values

        assert self._simulate_fn is not None

        # For standalone mode, temp may not be in forcing
        if self.snow_module == 'none' and 'temp' not in forcing:
            temp = np.zeros_like(precip)

        runoff, _ = self._simulate_fn(
            precip, temp, pet,
            params=params,
            day_of_year=day_of_year,
            warmup_days=self.warmup_days,
            latitude=self.latitude,
            si=self.si,
            use_jax=self._use_jax,
            snow_module=self.snow_module,
        )

        return runoff

    def _ensure_simulate_fn(self) -> bool:
        """Ensure simulation function is loaded."""
        if self._simulate_fn is not None:
            return True

        try:
            from jsacsma.model import simulate
            self._simulate_fn = simulate
            return True
        except ImportError as e:
            self.logger.error(f"Failed to import SAC-SMA model: {e}")
            return False

    def _initialize_model(self) -> bool:
        return self._ensure_simulate_fn()

    # =========================================================================
    # Native Gradient Support (JAX autodiff)
    # =========================================================================

    def supports_native_gradients(self) -> bool:
        """Check if native gradient computation is available.

        SAC-SMA supports native gradients via JAX autodiff when JAX is
        installed. The coupled Snow-17 + SAC-SMA lax.scan simulation is
        fully differentiable end-to-end.

        Returns:
            True if JAX is available.
        """
        return HAS_JAX and self._use_jax

    def compute_gradient(
        self,
        params: Dict[str, float],
        metric: str = 'kge'
    ) -> Optional[Dict[str, float]]:
        """Compute gradient of loss with respect to parameters.

        Uses JAX autodiff through the coupled Snow-17 + SAC-SMA
        simulation for efficient gradient computation.

        Args:
            params: Current parameter values (Snow-17 + SAC-SMA combined).
            metric: Metric to compute gradient for ('kge' or 'nse').

        Returns:
            Dictionary of parameter gradients, or None if JAX unavailable.
        """
        if not HAS_JAX or not self._use_jax:
            return None

        if not self._initialized:
            if not self.initialize():
                return None

        try:
            _ensure_x64()
            from jsacsma.losses import kge_loss, nse_loss

            assert self._forcing is not None
            precip = jnp.array(self._forcing['precip'])
            temp = jnp.array(self._forcing['temp'])
            pet = jnp.array(self._forcing['pet'])
            obs = jnp.array(self._observations)

            # Day of year from time index
            day_of_year = None
            if self._time_index is not None:
                day_of_year = jnp.array(self._time_index.dayofyear.values,
                                        dtype=float)

            latitude = self.latitude
            si = self.si
            snow_module = self.snow_module
            warmup = self.warmup_days
            cal_slice = _calibration_slice(self)

            def loss_fn(params_array, param_names):
                params_dict = dict(zip(param_names, params_array))
                if metric.lower() == 'nse':
                    return nse_loss(
                        params_dict, precip, temp, pet, obs,
                        warmup, use_jax=True,
                        day_of_year=day_of_year,
                        latitude=latitude, si=si,
                        snow_module=snow_module,
                        cal_slice=cal_slice,
                    )
                return kge_loss(
                    params_dict, precip, temp, pet, obs,
                    warmup, use_jax=True,
                    day_of_year=day_of_year,
                    latitude=latitude, si=si,
                    snow_module=snow_module,
                    cal_slice=cal_slice,
                )

            grad_fn = jax.grad(loss_fn)
            param_names = list(params.keys())
            param_values = jnp.array([params[k] for k in param_names])
            grad_values = grad_fn(param_values, param_names)

            return dict(zip(param_names, np.array(grad_values)))

        except Exception as e:  # noqa: BLE001 — calibration resilience
            self.logger.error(f"Error computing gradient: {e}")
            self.logger.debug(traceback.format_exc())
            return None

    def evaluate_with_gradient(
        self,
        params: Dict[str, float],
        metric: str = 'kge'
    ) -> Tuple[float, Optional[Dict[str, float]]]:
        """Evaluate loss and compute gradient in single pass.

        Uses JAX value_and_grad for efficient computation through the
        coupled Snow-17 + SAC-SMA simulation.

        Args:
            params: Parameter values (Snow-17 + SAC-SMA combined).
            metric: Metric to evaluate.

        Returns:
            Tuple of (loss_value, gradient_dict).
        """
        if not HAS_JAX or not self._use_jax:
            loss = self._evaluate_loss(params, metric)
            return loss, None

        if not self._initialized:
            if not self.initialize():
                return self.penalty_score, None

        try:
            _ensure_x64()
            from jsacsma.losses import kge_loss, nse_loss

            assert self._forcing is not None
            precip = jnp.array(self._forcing['precip'])
            temp = jnp.array(self._forcing['temp'])
            pet = jnp.array(self._forcing['pet'])
            obs = jnp.array(self._observations)

            # Day of year from time index
            day_of_year = None
            if self._time_index is not None:
                day_of_year = jnp.array(self._time_index.dayofyear.values,
                                        dtype=float)

            latitude = self.latitude
            si = self.si
            snow_module = self.snow_module
            warmup = self.warmup_days
            cal_slice = _calibration_slice(self)

            def loss_fn(params_array, param_names):
                params_dict = dict(zip(param_names, params_array))
                if metric.lower() == 'nse':
                    return nse_loss(
                        params_dict, precip, temp, pet, obs,
                        warmup, use_jax=True,
                        day_of_year=day_of_year,
                        latitude=latitude, si=si,
                        snow_module=snow_module,
                        cal_slice=cal_slice,
                    )
                return kge_loss(
                    params_dict, precip, temp, pet, obs,
                    warmup, use_jax=True,
                    day_of_year=day_of_year,
                    latitude=latitude, si=si,
                    snow_module=snow_module,
                    cal_slice=cal_slice,
                )

            value_and_grad_fn = jax.value_and_grad(loss_fn)
            param_names = list(params.keys())
            param_values = jnp.array([params[k] for k in param_names])
            loss_val, grad_values = value_and_grad_fn(param_values, param_names)

            gradient = dict(zip(param_names, np.array(grad_values)))
            return float(loss_val), gradient

        except Exception as e:  # noqa: BLE001 — calibration resilience
            self.logger.error(f"Error in evaluate_with_gradient: {e}")
            return self.penalty_score, None

    # =========================================================================
    # Static Worker Function for Process Pool
    # =========================================================================

    @staticmethod
    def evaluate_worker_function(task_data: Dict[str, Any]) -> Dict[str, Any]:
        return _evaluate_sacsma_parameters_worker(task_data)


def _evaluate_sacsma_parameters_worker(task_data: Dict[str, Any]) -> Dict[str, Any]:
    """Module-level worker function for process pool execution."""
    def signal_handler(signum, frame):
        sys.exit(1)

    try:
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)
    except ValueError:
        pass

    os.environ.update({
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
    })

    time.sleep(random.uniform(0.05, 0.2))  # nosec B311

    try:
        worker = SacSmaWorker(config=task_data.get('config'))
        task = WorkerTask.from_legacy_dict(task_data)
        result = worker.evaluate(task)
        return result.to_legacy_dict()
    except Exception as e:  # noqa: BLE001 — calibration resilience
        return {
            'individual_id': task_data.get('individual_id', -1),
            'params': task_data.get('params', {}),
            'score': ModelDefaults.PENALTY_SCORE,
            'error': f'SAC-SMA worker exception: {str(e)}\n{traceback.format_exc()}',
            'proc_id': task_data.get('proc_id', -1)
        }
