//! A residual network adds its scaled correction to the hand-written
//! evaluation; the hand evaluation itself stays available and unchanged.

use chess::eval::{evaluate, hand_eval};
use chess::nnue::{install, Mode, Network, HIDDEN, INPUTS};
use chess::position::Position;

#[test]
fn residual_network_adds_a_scaled_correction_to_hand_eval() {
    let hidden = 64usize;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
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
    let alpha_milli = 600;
    let network = Network {
        feature_weights: (0..INPUTS * hidden).map(|_| small(60)).collect(),
        feature_bias,
        output_weights,
        output_bias: 1234,
        scale: 400,
        mode: Mode::Residual,
        alpha_milli,
    };
    install(&network.to_bytes()).expect("a residual network installs");

    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ] {
        let pos = Position::from_fen(fen).unwrap();
        let hand = hand_eval(&pos);
        let raw = pos.network_eval().unwrap();
        let expected = (hand as i64 + raw as i64 * alpha_milli as i64 / 1000) as i32;
        assert_eq!(evaluate(&pos), expected, "{fen}");
    }
}
