//! Whole-record replay for supervised training. No automatic resets or partial results.

use numpy::{IntoPyArray, PyArray1, PyArray4, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use shogi_core::rules::material_balance;
use shogi_core::{Color, GameResult, GameState, HandPieceType, Move, Square};

use crate::action_mapper::ActionMapper;
use crate::katago_observation::{
    KATAGO_BUFFER_LEN, KATAGO_NUM_CHANNELS, KataGoObservationGenerator,
};
use crate::observation::ObservationGenerator;
use crate::spatial_action_mapper::SpatialActionMapper;
use crate::spectator_data::hand_piece_char;

/// One training example per move, always viewed by the player making that move.
#[pyclass]
pub struct ReplayResult {
    /// Pre-move KataGo features, shape (N, 50, 9, 9).
    #[pyo3(get)]
    observations: Py<PyArray4<f32>>,
    /// Spatial action indices for the played moves.
    #[pyo3(get)]
    policy_targets: Py<PyArray1<i64>>,
    /// Final win/draw/loss categories (0/1/2).
    #[pyo3(get)]
    value_targets: Py<PyArray1<i64>>,
    /// Raw post-move material differences, as in StepMetadata.
    #[pyo3(get)]
    material_balance: Py<PyArray1<i32>>,
}

fn parse_usi(text: &str) -> Option<Move> {
    fn square(file: u8, rank: u8) -> Option<Square> {
        Square::from_row_col(rank.checked_sub(b'a')?, b'9'.checked_sub(file)?).ok()
    }

    match text.as_bytes() {
        [piece, b'*', file, rank] => Some(Move::Drop {
            to: square(*file, *rank)?,
            piece_type: HandPieceType::ALL
                .into_iter()
                .find(|&hpt| hand_piece_char(hpt) == char::from(*piece))?,
        }),
        [sf, sr, df, dr] | [sf, sr, df, dr, b'+'] => Some(Move::Board {
            from: square(*sf, *sr)?,
            to: square(*df, *dr)?,
            promote: text.len() == 5,
        }),
        _ => None,
    }
}

/// Replay USI moves from "startpos" or a playable SFEN, labeling each with the
/// recorded outcome ("win_black", "win_white", or "draw"). max_ply controls
/// the same move-count feature as VecEnv; it does not truncate recorded games.
/// Raises ValueError for an invalid record, including moves after adjudication.
#[pyfunction]
#[pyo3(signature = (start_position, moves, outcome, max_ply = 500))]
pub fn replay_game(
    py: Python<'_>,
    start_position: &str,
    moves: Vec<String>,
    outcome: &str,
    max_ply: u32,
) -> PyResult<ReplayResult> {
    if !(1..=u16::MAX as u32).contains(&max_ply) {
        return Err(PyValueError::new_err("max_ply must be between 1 and 65535"));
    }
    let winner = match outcome {
        "win_black" => Some(Color::Black),
        "win_white" => Some(Color::White),
        "draw" => None,
        _ => return Err(PyValueError::new_err(format!("unknown outcome: {outcome}"))),
    };
    let n = moves.len();
    if n == 0 {
        return Err(PyValueError::new_err("game has no moves"));
    }
    let (mut game, ply_offset) = match start_position {
        "startpos" => (GameState::with_max_ply(max_ply), 0),
        sfen => GameState::from_sfen_with_ply_offset(sfen, max_ply)
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    };
    let mut observations = vec![0.0_f32; n * KATAGO_BUFFER_LEN];
    let mut policy = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut material = Vec::with_capacity(n);

    py.allow_threads(|| -> PyResult<()> {
        let generator = KataGoObservationGenerator::new();
        for (i, text) in moves.iter().enumerate() {
            let ply = i + 1;
            let legal = game.adjudicate_position();
            if game.result.is_terminal() {
                return Err(PyValueError::new_err(format!(
                    "ply {ply}: {text} after game ended ({:?})",
                    game.result
                )));
            }
            let mv = parse_usi(text)
                .filter(|mv| legal.contains(mv))
                .ok_or_else(|| PyValueError::new_err(format!("ply {ply}: illegal move {text}")))?;
            let mover = game.position.current_player;
            let action = SpatialActionMapper
                .encode(mv, mover)
                .map_err(PyRuntimeError::new_err)?;
            generator.generate_with_ply(
                &game,
                mover,
                ply_offset.saturating_add(game.ply),
                max_ply,
                &mut observations[i * KATAGO_BUFFER_LEN..ply * KATAGO_BUFFER_LEN],
            );
            policy.push(action as i64);
            values.push(match winner {
                Some(color) if color == mover => 0_i64,
                None => 1,
                Some(_) => 2,
            });
            game.make_move(mv);
            material.push(material_balance(&game.position, mover));
        }

        // A resignation or external adjudication need not reach a board ending.
        // A known board ending, however, must agree with the supplied label.
        game.check_termination();
        let consistent = match game.result {
            GameResult::InProgress | GameResult::MaxMoves => true,
            GameResult::Checkmate { winner: side }
            | GameResult::PerpetualCheck { winner: side } => winner == Some(side),
            GameResult::Repetition => winner.is_none(),
            GameResult::Impasse { winner: side } => winner == side,
        };
        if !consistent {
            return Err(PyValueError::new_err(format!(
                "outcome {outcome} contradicts {:?}",
                game.result
            )));
        }
        Ok(())
    })?;

    Ok(ReplayResult {
        observations: observations
            .into_pyarray(py)
            .reshape([n, KATAGO_NUM_CHANNELS, 9, 9])?
            .unbind(),
        policy_targets: policy.into_pyarray(py).unbind(),
        value_targets: values.into_pyarray(py).unbind(),
        material_balance: material.into_pyarray(py).unbind(),
    })
}
