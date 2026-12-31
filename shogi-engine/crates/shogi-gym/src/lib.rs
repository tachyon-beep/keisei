use pyo3::prelude::*;

mod action_mapper;
mod katago_observation;
mod observation;
mod replay;
mod spatial_action_mapper;
mod spectator;
mod spectator_data;
mod step_result;
mod vec_env;

/// Native module for shogi-gym RL environments.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<action_mapper::DefaultActionMapper>()?;
    m.add_class::<katago_observation::KataGoObservationGenerator>()?;
    m.add_class::<spatial_action_mapper::SpatialActionMapper>()?;
    m.add_class::<observation::DefaultObservationGenerator>()?;
    m.add_class::<vec_env::VecEnv>()?;
    m.add_class::<spectator::SpectatorEnv>()?;
    m.add_class::<replay::ReplayResult>()?;
    m.add_function(wrap_pyfunction!(replay::replay_game, m)?)?;
    m.add_class::<step_result::StepResult>()?;
    m.add_class::<step_result::ResetResult>()?;
    m.add_class::<step_result::StepMetadata>()?;
    Ok(())
}
