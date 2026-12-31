// shogi-engine/crates/shogi-gym/src/katago_observation.rs

//! KataGoObservationGenerator — 50-channel observation tensor.
//!
//! Channels 0-43:  Same as DefaultObservationGenerator (piece planes, hand, player, ply)
//! Channels 44-47: Repetition count (4 binary planes: 1×, 2×, 3×, 4×)
//! Channel  48:    Check indicator (1.0 if current player is in check)
//! Channel  49:    Reserved (zeros)

use pyo3::prelude::*;
use shogi_core::{Color, GameState};

use crate::observation::{ObservationGenerator, generate_base_channels};

pub const KATAGO_NUM_CHANNELS: usize = 50;
pub const KATAGO_NUM_SQUARES: usize = 81;
pub const KATAGO_BUFFER_LEN: usize = KATAGO_NUM_CHANNELS * KATAGO_NUM_SQUARES;

#[pyclass]
pub struct KataGoObservationGenerator;

impl KataGoObservationGenerator {
    pub fn new() -> Self {
        KataGoObservationGenerator
    }
}

impl Default for KataGoObservationGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl ObservationGenerator for KataGoObservationGenerator {
    fn channels(&self) -> usize {
        KATAGO_NUM_CHANNELS
    }

    fn generate(&self, state: &GameState, perspective: Color, buffer: &mut [f32]) {
        self.generate_with_ply(state, perspective, state.ply, buffer);
    }
}

impl KataGoObservationGenerator {
    pub(crate) fn generate_with_ply(
        &self,
        state: &GameState,
        perspective: Color,
        ply: u32,
        buffer: &mut [f32],
    ) {
        assert_eq!(
            buffer.len(),
            KATAGO_BUFFER_LEN,
            "buffer must have length {} (got {})",
            KATAGO_BUFFER_LEN,
            buffer.len()
        );

        buffer.fill(0.0);

        // --- Channels 0-43: shared base channels ---
        generate_base_channels(state, perspective, ply, buffer);

        let pos = &state.position;

        // --- Channels 44-47: Repetition count (binary planes) ---
        let current_hash = pos.hash;
        let raw_count = state
            .repetition_map
            .get(&current_hash)
            .copied()
            .unwrap_or(0);
        // raw_count starts at 1 for the initial position (see GameState::from_position
        // which does repetition_map.insert(hash, 1)). After each return to the same
        // position, make_move increments it. So:
        //   raw_count=1 → first occurrence (no prior repetitions)
        //   raw_count=2 → seen once before
        //   raw_count=3 → seen twice before
        //   raw_count=4 → seen three times before (sennichite)
        //
        // Subtract 1 to get "number of prior repetitions":
        let prior_reps = raw_count.saturating_sub(1);
        // Channel 44 = 1 prior rep, channel 45 = 2, channel 46 = 3, channel 47 = 4+
        if (1..=3).contains(&prior_reps) {
            let ch = 44 + (prior_reps as usize - 1);
            let start = ch * KATAGO_NUM_SQUARES;
            buffer[start..start + KATAGO_NUM_SQUARES].fill(1.0);
        } else if prior_reps >= 4 {
            let start = 47 * KATAGO_NUM_SQUARES;
            buffer[start..start + KATAGO_NUM_SQUARES].fill(1.0);
        }
        // prior_reps == 0: all repetition channels stay 0.0 (first occurrence)

        // --- Channel 48: Check indicator ---
        // 1.0 if the perspective player's king is in check.
        if state.is_color_in_check(perspective) {
            let start = 48 * KATAGO_NUM_SQUARES;
            buffer[start..start + KATAGO_NUM_SQUARES].fill(1.0);
        }

        // Channel 49: Reserved (already zeroed)
    }
}

#[pymethods]
impl KataGoObservationGenerator {
    #[new]
    pub fn py_new() -> Self {
        KataGoObservationGenerator::new()
    }

    #[getter]
    pub fn channels(&self) -> usize {
        KATAGO_NUM_CHANNELS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_core::GameState;

    fn make_gen() -> KataGoObservationGenerator {
        KataGoObservationGenerator::new()
    }

    fn make_buffer() -> Vec<f32> {
        vec![0.0_f32; KATAGO_BUFFER_LEN]
    }

    #[test]
    fn test_katago_channels() {
        let obs_gen = make_gen();
        assert_eq!(
            <KataGoObservationGenerator as ObservationGenerator>::channels(&obs_gen),
            50
        );
    }

    #[test]
    fn test_katago_buffer_length() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);
        assert_eq!(buf.len(), 50 * 81);
    }

    #[test]
    fn test_katago_startpos_pieces_match_default() {
        // Channels 0-27 should be identical to DefaultObservationGenerator
        use crate::observation::{BUFFER_LEN, DefaultObservationGenerator};

        let katago_gen = make_gen();
        let default_gen = DefaultObservationGenerator::new();
        let state = GameState::new();

        let mut katago_buf = make_buffer();
        let mut default_buf = vec![0.0_f32; BUFFER_LEN];

        katago_gen.generate(&state, Color::Black, &mut katago_buf);
        default_gen.generate(&state, Color::Black, &mut default_buf);

        // Compare channels 0-27 (piece planes)
        for ch in 0..28 {
            for sq in 0..81 {
                assert_eq!(
                    katago_buf[ch * 81 + sq],
                    default_buf[ch * 81 + sq],
                    "Mismatch at ch={}, sq={} (piece planes)",
                    ch,
                    sq
                );
            }
        }

        // Compare channels 28-43 (hand + meta)
        for ch in 28..44 {
            for sq in 0..81 {
                assert_eq!(
                    katago_buf[ch * 81 + sq],
                    default_buf[ch * 81 + sq],
                    "Mismatch at ch={}, sq={} (hand/meta planes)",
                    ch,
                    sq
                );
            }
        }
    }

    #[test]
    fn test_katago_no_nan() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);
        for (i, val) in buf.iter().enumerate() {
            assert!(!val.is_nan(), "NaN at buffer position {}", i);
        }
    }

    #[test]
    fn test_katago_reserved_channel_49_zero() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);
        let start = 49 * 81;
        for i in 0..81 {
            assert_eq!(buf[start + i], 0.0, "ch49[{}] should be 0.0", i);
        }
    }

    // -------------------------------------------------------------------
    // Repetition channel tests (Task 3)
    // -------------------------------------------------------------------

    /// Helper: create a state with a known repetition count by directly
    /// setting the repetition_map. This avoids fragile move sequences
    /// that depend on exact legal move generator behavior.
    fn make_state_with_repetition_count(count: u8) -> GameState {
        let mut state = GameState::new();
        let hash = state.position.hash;
        // repetition_map starts at 1 for initial position.
        // We set it to count+1 so prior_reps = (count+1)-1 = count.
        state.repetition_map.insert(hash, count + 1);
        state
    }

    #[test]
    fn test_repetition_channels_zero_at_startpos() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        for ch in 44..=47 {
            let start = ch * 81;
            for sq in 0..81 {
                assert_eq!(
                    buf[start + sq],
                    0.0,
                    "ch{}[{}] should be 0.0 at startpos (no prior repetitions)",
                    ch,
                    sq
                );
            }
        }
    }

    #[test]
    fn test_repetition_channel_44_after_one_repeat() {
        let obs_gen = make_gen();
        let state = make_state_with_repetition_count(1);
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start44 = 44 * 81;
        for sq in 0..81 {
            assert_eq!(
                buf[start44 + sq],
                1.0,
                "ch44[{}] should be 1.0 after 1 repetition",
                sq
            );
        }

        for ch in 45..=47 {
            let start = ch * 81;
            assert_eq!(
                buf[start], 0.0,
                "ch{}[0] should be 0.0 after 1 repetition",
                ch
            );
        }
    }

    #[test]
    fn test_repetition_channel_45_after_two_repeats() {
        let obs_gen = make_gen();
        let state = make_state_with_repetition_count(2);
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start45 = 45 * 81;
        assert_eq!(buf[start45], 1.0, "ch45 should be 1.0 after 2 repetitions");

        let start44 = 44 * 81;
        assert_eq!(buf[start44], 0.0, "ch44 should be 0.0 after 2 repetitions");
    }

    #[test]
    fn test_repetition_channel_46_after_three_repeats() {
        let obs_gen = make_gen();
        let state = make_state_with_repetition_count(3);
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start46 = 46 * 81;
        assert_eq!(buf[start46], 1.0, "ch46 should be 1.0 after 3 repetitions");
    }

    #[test]
    fn test_repetition_channel_47_after_four_repeats() {
        let obs_gen = make_gen();
        let state = make_state_with_repetition_count(4);
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start47 = 47 * 81;
        assert_eq!(buf[start47], 1.0, "ch47 should be 1.0 after 4+ repetitions");

        for ch in 44..=46 {
            assert_eq!(
                buf[ch * 81],
                0.0,
                "ch{} should be 0.0 after 4 repetitions",
                ch
            );
        }
    }

    #[test]
    fn test_repetition_channels_mutually_exclusive() {
        let obs_gen = make_gen();

        for reps in 0..=4u8 {
            let state = make_state_with_repetition_count(reps);
            let mut buf = make_buffer();
            obs_gen.generate(&state, Color::Black, &mut buf);

            let mut active_channels = Vec::new();
            for ch in 44..=47 {
                if buf[ch * 81] == 1.0 {
                    active_channels.push(ch);
                }
            }

            if reps == 0 {
                assert!(
                    active_channels.is_empty(),
                    "No repetition channel should be active at reps=0, got {:?}",
                    active_channels
                );
            } else {
                assert_eq!(
                    active_channels.len(),
                    1,
                    "Exactly one repetition channel should be active at reps={}, got {:?}",
                    reps,
                    active_channels
                );
            }
        }
    }

    // -------------------------------------------------------------------
    // Check indicator channel tests (Task 4)
    // -------------------------------------------------------------------

    #[test]
    fn test_check_channel_not_in_check() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start48 = 48 * 81;
        for sq in 0..81 {
            assert_eq!(
                buf[start48 + sq],
                0.0,
                "ch48[{}] should be 0.0 when not in check",
                sq
            );
        }
    }

    #[test]
    fn test_check_channel_in_check() {
        use shogi_core::{Piece, PieceType, Position, Square};

        let obs_gen = make_gen();

        // Black king in check from White rook on same file
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let state = GameState::from_position(pos, 500);
        assert!(
            state.is_in_check(),
            "Black king should be in check from White rook"
        );

        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start48 = 48 * 81;
        for sq in 0..81 {
            assert_eq!(
                buf[start48 + sq],
                1.0,
                "ch48[{}] should be 1.0 when in check",
                sq
            );
        }
    }

    #[test]
    fn test_check_channel_white_perspective() {
        use shogi_core::{Piece, PieceType, Position, Square};

        let obs_gen = make_gen();

        // White king in check from Black rook
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Rook, Color::Black, false),
        );
        pos.current_player = Color::White;
        pos.hash = pos.compute_hash();

        let state = GameState::from_position(pos, 500);
        assert!(state.is_in_check(), "White king should be in check");

        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::White, &mut buf);

        let start48 = 48 * 81;
        for sq in 0..81 {
            assert_eq!(
                buf[start48 + sq],
                1.0,
                "ch48[{}] should be 1.0 for White in check",
                sq
            );
        }
    }

    #[test]
    fn test_repetition_saturation_at_high_count() {
        let obs_gen = make_gen();
        let mut state = GameState::new();
        let hash = state.position.hash;
        // Set repetition count to 10 (raw_count=11, prior_reps=10)
        state.repetition_map.insert(hash, 11);

        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        // Channel 47 should be 1.0 (saturated at 4+)
        assert_eq!(buf[47 * 81], 1.0, "ch47 should be 1.0 at reps=10");
        for ch in 44..=46 {
            assert_eq!(buf[ch * 81], 0.0, "ch{} should be 0.0 at reps=10", ch);
        }
    }

    #[test]
    #[should_panic(expected = "buffer must have length")]
    fn test_wrong_buffer_length_panics() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut bad_buf = vec![0.0_f32; 100]; // wrong size
        obs_gen.generate(&state, Color::Black, &mut bad_buf);
    }

    /// Verify that GameState::from_position inserts the initial hash at count=1.
    /// The repetition channel encoding assumes raw_count starts at 1 for a first
    /// occurrence and uses saturating_sub(1) to derive prior repetitions. If
    /// from_position does NOT insert the initial hash, raw_count would be 0 and
    /// prior_reps would be 0 (correct by coincidence), but a subsequent return to
    /// the same position would give raw_count=1 instead of 2, making channel 44
    /// (1 prior rep) not light when it should.
    #[test]
    fn test_from_position_inserts_initial_hash() {
        use shogi_core::{Piece, PieceType, Position, Square};

        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let state = GameState::from_position(pos, 500);

        // The repetition_map should contain the initial position hash at count=1
        let hash = state.position.hash;
        let count = state.repetition_map.get(&hash).copied();
        assert_eq!(
            count,
            Some(1),
            "from_position must insert the initial hash at count=1, got {:?}",
            count,
        );

        // Verify the observation channels: no prior repetitions → all rep channels zero
        let obs_gen = make_gen();
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);
        for ch in 44..=47 {
            let start = ch * 81;
            assert!(
                buf[start..start + 81].iter().all(|&v| v == 0.0),
                "Channel {} should be zero for first occurrence (raw_count=1, prior_reps=0)",
                ch,
            );
        }
    }

    #[test]
    fn test_check_channel_perspective_mismatch() {
        use shogi_core::{Piece, PieceType, Position, Square};

        let obs_gen = make_gen();

        // White is in check (current_player=White), but we request Black's perspective.
        // Channel 48 should be 0.0 because it reflects the perspective player's check
        // status, and Black is NOT in check.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Rook, Color::Black, false),
        );
        pos.current_player = Color::White;
        pos.hash = pos.compute_hash();

        let state = GameState::from_position(pos, 500);
        assert!(state.is_in_check(), "White should be in check");

        let mut buf = make_buffer();
        // Request Black's perspective even though White is to move
        obs_gen.generate(&state, Color::Black, &mut buf);

        // Channel 48 reflects the PERSPECTIVE player's check status.
        // Black is not in check, so ch48 should be 0.0.
        let start48 = 48 * 81;
        assert_eq!(
            buf[start48], 0.0,
            "ch48 should be 0.0 (perspective=Black is not in check, even though current_player=White is)"
        );
    }

    #[test]
    fn test_check_channel_perspective_player_in_check() {
        use shogi_core::{Piece, PieceType, Position, Square};

        let obs_gen = make_gen();

        // Black is in check (attacked by White rook), but current_player=White.
        // Request Black's perspective — ch48 should be 1.0 because Black IS in check.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::White;
        pos.hash = pos.compute_hash();

        let state = GameState::from_position(pos, 500);
        assert!(!state.is_in_check(), "White should not be in check");
        assert!(
            state.is_color_in_check(Color::Black),
            "Black should be in check"
        );

        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        let start48 = 48 * 81;
        assert_eq!(
            buf[start48], 1.0,
            "ch48 should be 1.0 (perspective=Black IS in check)"
        );
    }

    // ===================================================================
    // Gap #9a: Empty board observation
    // ===================================================================

    /// An empty board (kings only, no other pieces) should produce mostly-zero observation.
    #[test]
    fn test_katago_observation_minimal_board() {
        use shogi_core::{Piece, PieceType, Position, Square};

        let obs_gen = make_gen();

        // Minimal valid position: just two kings
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let state = GameState::from_position(pos, 500);
        let mut buf = make_buffer();
        obs_gen.generate(&state, Color::Black, &mut buf);

        // Most piece planes (channels 0-27 for 14 piece types × 2 colors) should be
        // almost all zero (only 2 squares occupied by kings)
        let piece_channels_end = 28 * 81; // approximate: 28 piece planes
        let nonzero_in_piece_planes = buf[..piece_channels_end]
            .iter()
            .filter(|&&v| v != 0.0)
            .count();
        // Should have very few non-zero values (just the 2 king positions)
        assert!(
            nonzero_in_piece_planes <= 4, // 2 kings, potentially 2 planes each
            "Minimal board should have very few non-zero piece plane values, got {}",
            nonzero_in_piece_planes
        );

        // Hand planes should all be zero (no pieces in hand)
        let hand_start = 28 * 81;
        let hand_end = 42 * 81;
        if hand_end <= buf.len() {
            let nonzero_hand = buf[hand_start..hand_end]
                .iter()
                .filter(|&&v| v != 0.0)
                .count();
            assert_eq!(
                nonzero_hand, 0,
                "No pieces in hand, so hand planes should be all zero"
            );
        }

        // Repetition channels (44-47) should be all zero (first occurrence)
        let rep_start = 44 * 81;
        let rep_end = 48 * 81;
        let nonzero_rep = buf[rep_start..rep_end]
            .iter()
            .filter(|&&v| v != 0.0)
            .count();
        assert_eq!(
            nonzero_rep, 0,
            "First occurrence should have zero repetition channels"
        );

        // Check channel (48) should be zero (no check)
        let check_start = 48 * 81;
        let check_end = 49 * 81;
        let nonzero_check = buf[check_start..check_end]
            .iter()
            .filter(|&&v| v != 0.0)
            .count();
        assert_eq!(nonzero_check, 0, "No check on minimal board");

        // Reserved channel (49) should be all zero
        let reserved_start = 49 * 81;
        let reserved_end = 50 * 81;
        let nonzero_reserved = buf[reserved_start..reserved_end]
            .iter()
            .filter(|&&v| v != 0.0)
            .count();
        assert_eq!(nonzero_reserved, 0, "Reserved channel should be all zero");
    }

    /// Buffer length mismatch should panic.
    #[test]
    #[should_panic(expected = "buffer must have length")]
    fn test_katago_observation_wrong_buffer_length() {
        let obs_gen = make_gen();
        let state = GameState::new();
        let mut buf = vec![0.0f32; 100]; // wrong size
        obs_gen.generate(&state, Color::Black, &mut buf);
    }
}
