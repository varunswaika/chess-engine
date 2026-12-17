//! The network's sums are updated move by move; they must always equal the
//! sums of the same position set up from scratch, at the supported widths.

use std::sync::OnceLock;

use chess::bitboard::{BLACK, KING, KNIGHT, PAWN, QUEEN, WHITE};
use chess::nnue::{install, Mode, Network, HIDDEN, INPUTS, QA, QB};
use chess::notation::find_move;
use chess::position::Position;
use chess::search::MATE_BOUND;

fn random_network(hidden: usize, mut seed: u64) -> Network {
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut small = |limit: u64| (random() % (2 * limit + 1)) as i16 - limit as i16;
    let mut feature_bias = [0i16; HIDDEN];
    feature_bias[..hidden].iter_mut().for_each(|b| *b = small(60));
    let mut output_weights = [0i16; 2 * HIDDEN];
    output_weights[..2 * hidden].iter_mut().for_each(|w| *w = small(60));
    Network {
        feature_weights: (0..INPUTS * hidden).map(|_| small(60)).collect(),
        feature_bias,
        output_weights,
        output_bias: 1234,
        scale: 400,
        mode: Mode::Replace,
        alpha_milli: 1000,
    }
}

fn install_test_network() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let network = random_network(HIDDEN, 0x9e37_79b9_7f4a_7c15);
        install(&network.to_bytes()).expect("the network round-trips through its file format");
    });
}

fn check_line(fen: &str, moves: &[&str]) {
    install_test_network();
    let mut pos = Position::from_fen(fen).unwrap();
    let mut played = Vec::new();
    for &text in moves {
        let m = find_move(&pos, text).unwrap_or_else(|| panic!("{text} should be legal in {}", pos.fen()));
        pos.make(m);
        played.push(m);
        let fresh = Position::from_fen(&pos.fen()).unwrap();
        assert_eq!(pos.accumulator(), fresh.accumulator(), "after {text} in {}", pos.fen());
        assert_eq!(pos.network_eval(), fresh.network_eval(), "after {text} in {}", pos.fen());
    }
    while let Some(m) = played.pop() {
        pos.unmake(m);
        let fresh = Position::from_fen(&pos.fen()).unwrap();
        assert_eq!(pos.accumulator(), fresh.accumulator(), "after unmaking in {}", pos.fen());
        assert_eq!(pos.network_eval(), fresh.network_eval(), "after unmaking in {}", pos.fen());
    }
    assert_eq!(pos.fen(), fen);
}

#[test]
fn incremental_accumulator_matches_a_fresh_one() {
    install_test_network();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // Random games: castling, en passant and promotions all turn up.
    for _ in 0..40 {
        let mut pos = Position::start();
        let mut line = Vec::new();
        for _ in 0..120 {
            let list = chess::movegen::legal_moves(&pos);
            if list.is_empty() {
                break;
            }
            let m = list.as_slice()[(random() % list.len() as u64) as usize];
            pos.make(m);
            line.push(m);
            let fresh = Position::from_fen(&pos.fen()).unwrap();
            assert_eq!(pos.accumulator(), fresh.accumulator(), "after {}", pos.fen());
            assert_eq!(pos.network_eval(), fresh.network_eval(), "after {}", pos.fen());
        }
        while let Some(m) = line.pop() {
            pos.unmake(m);
        }
        assert_eq!(pos.accumulator(), Position::start().accumulator());
        assert_eq!(pos.network_eval(), Position::start().network_eval());
    }
}

#[test]
fn incremental_accumulator_matches_fresh_sums_through_special_moves() {
    let castle = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1";
    check_line(castle, &["e1g1", "e8g8"]);
    check_line(castle, &["e1c1", "e8c8"]);
    check_line("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", &["e5d6"]);
    check_line("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1", &["e4d3"]);
    check_line("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", &["a7a8q"]);
    check_line("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", &["a7b8q"]);
    check_line("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", &["a2a1q"]);
}

#[test]
fn networks_round_trip_at_each_width() {
    for (hidden, seed) in [(64usize, 1u64), (128, 3u64), (256, 4u64), (HIDDEN, 2u64)] {
        let network = random_network(hidden, seed);
        let bytes = network.to_bytes();
        let expected = 12 + 2 * (INPUTS * hidden + hidden + 2 * hidden) + 4;
        assert_eq!(bytes.len(), expected);
        assert_eq!(&bytes[..4], b"CNN1");
        assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), hidden as i32);

        let loaded = Network::from_bytes(&bytes).expect("the network loads back");
        assert_eq!(loaded.hidden(), hidden);
        assert_eq!(loaded.to_bytes(), bytes);

        let mut incremental = network.empty();
        let mut fresh = loaded.empty();
        for (colour, piece, sq) in
            [(WHITE, KING, 4), (BLACK, KING, 60), (WHITE, PAWN, 12), (BLACK, KNIGHT, 42), (WHITE, QUEEN, 59)]
        {
            network.add(&mut incremental, colour, piece, sq);
            loaded.add(&mut fresh, colour, piece, sq);
        }
        network.remove(&mut incremental, WHITE, PAWN, 12);
        loaded.remove(&mut fresh, WHITE, PAWN, 12);
        assert_eq!(incremental, fresh);
        for side in [WHITE, BLACK] {
            assert_eq!(network.evaluate(&incremental, side), loaded.evaluate(&fresh, side));
        }

        let mut too_wide = bytes.clone();
        too_wide[4..8].copy_from_slice(&((HIDDEN + 1) as i32).to_le_bytes());
        assert!(Network::from_bytes(&too_wide).is_err());
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    }
}

#[test]
fn extreme_network_weights_do_not_overflow() {
    let network = Network {
        feature_weights: vec![i16::MAX; INPUTS * HIDDEN],
        feature_bias: [i16::MAX; HIDDEN],
        output_weights: [i16::MAX; 2 * HIDDEN],
        output_bias: i32::MAX,
        scale: i32::MAX,
        mode: Mode::Replace,
        alpha_milli: 1000,
    };
    let mut accumulator = vec![0i16; 2 * HIDDEN];
    network.add(&mut accumulator, WHITE, 0, 0);
    network.add(&mut accumulator, WHITE, 0, 1);
    network.add(&mut accumulator, WHITE, 0, 2);
    network.remove(&mut accumulator, WHITE, 0, 2);
    network.remove(&mut accumulator, WHITE, 0, 1);
    network.remove(&mut accumulator, WHITE, 0, 0);
    assert_eq!(accumulator, vec![0i16; 2 * HIDDEN]);

    let saturated = vec![QA as i16; 2 * HIDDEN];
    assert_eq!(network.evaluate(&saturated, WHITE), MATE_BOUND - 1);
    let negative = Network { scale: i32::MIN, ..network };
    assert_eq!(negative.evaluate(&saturated, WHITE), -(MATE_BOUND - 1));
}

#[test]
fn output_scaling_matches_wide_arithmetic() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for scale in [1, 270, -270, 100_000, i32::MAX, i32::MIN] {
        let net = Network {
            feature_weights: vec![0; INPUTS * HIDDEN],
            feature_bias: [0; HIDDEN],
            output_weights: [i16::MAX; 2 * HIDDEN],
            output_bias: -12345678,
            scale,
            mode: Mode::Replace,
            alpha_milli: 1000,
        };
        for _ in 0..20 {
            let accumulator: Vec<i16> =
                (0..2 * HIDDEN).map(|_| (random() % (QA as u64 + 1)) as i16).collect();
            let sum: i64 = [WHITE, BLACK]
                .into_iter()
                .flat_map(|side| {
                    accumulator[side * HIDDEN..(side + 1) * HIDDEN]
                        .iter()
                        .zip(net.output_weights[side * HIDDEN..(side + 1) * HIDDEN].iter())
                        .map(|(&a, &w)| (a as i32).clamp(0, QA) as i64 * w as i64)
                })
                .sum();
            let wide = ((sum as i128 + net.output_bias as i128) * scale as i128 / (QA * QB) as i128)
                .clamp(-(MATE_BOUND as i128 - 1), MATE_BOUND as i128 - 1) as i32;
            assert_eq!(net.evaluate(&accumulator, WHITE), wide, "scale {scale}");
        }
    }
}

#[test]
fn each_supported_width_matches_wide_arithmetic_for_both_sides() {
    for hidden in [64usize, 128, 256, 512] {
        let network = Network {
            feature_weights: vec![0; INPUTS * hidden],
            feature_bias: [0; HIDDEN],
            output_weights: [i16::MAX; 2 * HIDDEN],
            output_bias: -12345678,
            scale: 270,
            mode: Mode::Replace,
            alpha_milli: 1000,
        };
        let mut seed = 0x0f0f_1234_5678_9abc_u64 ^ hidden as u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut accumulator = vec![0i16; 2 * hidden];
        for _ in 0..40 {
            for x in &mut accumulator {
                *x = (random() % (2 * QA as u64 + 1)) as i16 - QA as i16;
            }
            for side in [WHITE, BLACK] {
                let sum: i64 = [side, side ^ 1]
                    .into_iter()
                    .zip([&network.output_weights[..hidden], &network.output_weights[hidden..2 * hidden]])
                    .flat_map(|(perspective, weights)| {
                        accumulator[perspective * hidden..(perspective + 1) * hidden]
                            .iter()
                            .zip(weights.iter())
                            .map(|(&a, &w)| (a as i32).clamp(0, QA) as i64 * w as i64)
                    })
                    .sum();
                let wide = ((sum as i128 + network.output_bias as i128) * network.scale as i128
                    / (QA * QB) as i128)
                    .clamp(-(MATE_BOUND as i128 - 1), MATE_BOUND as i128 - 1) as i32;
                assert_eq!(network.evaluate(&accumulator, side), wide, "hidden {hidden} side {side}");
            }
        }
    }
}

#[test]
fn undo_and_null_restore_every_field() {
    install_test_network();
    let mut seed = 0xdead_beef_cafe_f00du64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..6 {
        let mut pos = Position::start();
        for _ in 0..60 {
            let list = chess::movegen::legal_moves(&pos);
            if list.is_empty() {
                break;
            }
            let m = list.as_slice()[(random() % list.len() as u64) as usize];
            let before = (pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval());
            pos.make(m);
            assert_eq!(pos.hash, pos.compute_hash());
            let fresh = Position::from_fen(&pos.fen()).unwrap();
            assert_eq!(pos.network_eval(), fresh.network_eval());
            pos.unmake(m);
            assert_eq!((pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval()), before);
            pos.make(m);
            if !pos.in_check() && random() % 5 == 0 {
                let before = (pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval());
                pos.make_null();
                assert_eq!(pos.hash, pos.compute_hash());
                let fresh = Position::from_fen(&pos.fen()).unwrap();
                assert_eq!(pos.network_eval(), fresh.network_eval());
                pos.unmake_null();
                assert_eq!((pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval()), before);
            }
        }
    }
}

#[test]
fn hybrid_networks_round_trip_and_combine() {
    for (mode, alpha_milli, expected) in
        [(Mode::Residual, 600, 35 + 120 * 600 / 1000), (Mode::Blend, 500, ((1000 - 500) * 35 + 500 * 120) / 1000)]
    {
        let mut network = random_network(64, 7);
        network.mode = mode;
        network.alpha_milli = alpha_milli;
        let bytes = network.to_bytes();
        assert_eq!(&bytes[..4], b"CRES");
        assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), 64);
        assert_eq!(i32::from_le_bytes(bytes[8..12].try_into().unwrap()), 400);
        let expected_code = match mode {
            Mode::Residual => 1,
            Mode::Blend => 2,
            _ => unreachable!(),
        };
        assert_eq!(i32::from_le_bytes(bytes[12..16].try_into().unwrap()), expected_code);
        assert_eq!(i32::from_le_bytes(bytes[16..20].try_into().unwrap()), alpha_milli);
        let expected_len = 20 + 2 * (INPUTS * 64 + 64 + 128) + 4;
        assert_eq!(bytes.len(), expected_len);

        let loaded = Network::from_bytes(&bytes).expect("the hybrid network loads back");
        assert_eq!(loaded.mode, mode);
        assert_eq!(loaded.alpha_milli, alpha_milli);
        assert_eq!(loaded.to_bytes(), bytes);
        assert_eq!(loaded.combine(120, 35), expected);
    }

    let mut network = random_network(64, 7);
    network.mode = Mode::Residual;
    network.alpha_milli = 500;
    let bytes = network.to_bytes();
    let mut bad_mode = bytes.clone();
    bad_mode[12..16].copy_from_slice(&9i32.to_le_bytes());
    assert!(Network::from_bytes(&bad_mode).is_err());
    let mut bad_alpha = bytes;
    bad_alpha[16..20].copy_from_slice(&1001i32.to_le_bytes());
    assert!(Network::from_bytes(&bad_alpha).is_err());
}
