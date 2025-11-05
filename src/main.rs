/// Implements the Viterbi algorithm to find the most likely sequence of hidden states.
///
/// This function operates in log-space to prevent numerical underflow.
///
/// # Arguments
///
/// * `observations`: A slice of observation indices.
/// * `num_states`: The total number of hidden states (e.g., 0, 1, ...).
/// * `start_prob`: A slice of initial state probabilities.
/// * `trans_prob`: A 2D slice (matrix) where `trans_prob[i][j]` is the
///                 log-probability of transitioning from state `i` to state `j`.
/// * `emit_prob`: A 2D slice (matrix) where `emit_prob[i][k]` is the
///                log-probability of emitting observation `k` from state `i`.
///
/// # Returns
///
/// A tuple containing:
/// 1. `Vec<usize>`: The most likely sequence of hidden state indices.
/// 2. `f64`: The log-probability of this sequence.
///
pub fn viterbi(
    observations: &[usize],
    num_states: usize,
    start_prob: &[f64],
    trans_prob: &[Vec<f64>], // P(j | i) -> trans_prob[i][j]
    emit_prob: &[Vec<f64>],  // P(k | i) -> emit_prob[i][k]
) -> (Vec<usize>, f64) {
    let num_obs = observations.len();
    if num_obs == 0 {
        return (Vec::new(), 0.0);
    }

    // --- 0. Convert probabilities to log-space ---
    // We handle log(0) by replacing it with f64::NEG_INFINITY.
    // This allows the math (additions) to work out correctly.
    let log_start = start_prob.iter().map(|&p| p.ln()).collect::<Vec<_>>();
    
    let log_trans = trans_prob
        .iter()
        .map(|row| row.iter().map(|&p| p.ln()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
        
    let log_emit = emit_prob
        .iter()
        .map(|row| row.iter().map(|&p| p.ln()).collect::<Vec<_>>())
        .collect::<Vec<_>>();

    // --- 1. Initialisation (Time t = 0) ---
    // viterbi_table[s][t] = max log-probability of any path ending in state s at time t
    let mut viterbi_table = vec![vec![f64::NEG_INFINITY; num_obs]; num_states];
    // backpointers[s][t] = the state at t-1 that maximises the probability of being in state s at time t
    let mut backpointers = vec![vec![0; num_obs]; num_states];

    let first_obs_idx = observations[0];
    for s in 0..num_states {
        // Log-prob of starting in state 's' and emitting the first observation
        viterbi_table[s][0] = log_start[s] + log_emit[s][first_obs_idx];
        // Backpointers at t=0 are not used, but we initialise to 0
        backpointers[s][0] = 0; 
    }

    // --- 2. Recursion (Time t = 1 to T-1) ---
    for t in 1..num_obs {
        let obs_idx = observations[t];
        for s in 0..num_states { // Current state 's'
            let mut max_log_prob = f64::NEG_INFINITY;
            let mut best_prev_state = 0;

            // Find the previous state 'prev_s' that maximises the probability
            for prev_s in 0..num_states {
                // Prob(path to prev_s) + Prob(transition from prev_s to s)
                let prob = viterbi_table[prev_s][t - 1] + log_trans[prev_s][s];
                
                if prob > max_log_prob {
                    max_log_prob = prob;
                    best_prev_state = prev_s;
                }
            }

            // Store the max probability and the corresponding backpointer
            // Add the emission probability for the current observation
            viterbi_table[s][t] = max_log_prob + log_emit[s][obs_idx];
            backpointers[s][t] = best_prev_state;
        }
    }

    // --- 3. Termination ---
    // Find the most likely state at the end of the sequence
    let mut max_final_log_prob = f64::NEG_INFINITY;
    let mut best_last_state = 0;

    for s in 0..num_states {
        if viterbi_table[s][num_obs - 1] > max_final_log_prob {
            max_final_log_prob = viterbi_table[s][num_obs - 1];
            best_last_state = s;
        }
    }

    // --- 4. Backtracking ---
    // Reconstruct the most likely path
    let mut path = vec![0; num_obs];
    path[num_obs - 1] = best_last_state;

    // Start from the second-to-last observation and trace backwards
    for t in (0..num_obs - 1).rev() { // t = T-2 down to 0
        // The state at time 't' is the one stored in the backpointer
        // from the state at time 't+1'
        path[t] = backpointers[path[t + 1]][t + 1];
    }

    (path, max_final_log_prob)
}

fn main() {
    // ## Example: The classic "Weather" HMM ##
    //
    // We want to guess the weather (hidden state) based on
    // what activity someone does (observation).
    //
    // --- States (Hidden) ---
    // 0: Sunny
    // 1: Rainy
    let states = ["Sunny", "Rainy"];
    let num_states = states.len();

    // --- Observations (Visible) ---
    // 0: Walk
    // 1: Shop
    // 2: Clean
    let observations_map = ["Walk", "Shop", "Clean"];
    
    // Our observed sequence of activities
    let observations_seq = vec![0, 1, 2]; // [Walk, Shop, Clean]

    // --- Probabilities ---

    // 1. Start Probabilities: P(Start in State)
    // P(Sunny) = 0.6, P(Rainy) = 0.4
    let start_prob = vec![0.6, 0.4];

    // 2. Transition Probabilities: P(To | From)
    //            To=Sunny, To=Rainy
    // From=Sunny: [ 0.7   ,  0.3    ]
    // From=Rainy: [ 0.4   ,  0.6    ]
    let trans_prob = vec![
        //   Sunny, Rainy
        vec![0.7,   0.3], // From Sunny
        vec![0.4,   0.6], // From Rainy
    ];

    // 3. Emission Probabilities: P(Obs | State)
    //            Obs=Walk, Obs=Shop, Obs=Clean
    // State=Sunny: [ 0.6   ,  0.3    ,  0.1    ]
    // State=Rainy: [ 0.1   ,  0.4    ,  0.5    ]
    let emit_prob = vec![
        //   Walk,  Shop,  Clean
        vec![0.6,   0.3,   0.1], // From Sunny
        vec![0.1,   0.4,   0.5], // From Rainy
    ];

    // --- Run the Algorithm ---
    let (path_indices, log_prob) = viterbi(
        &observations_seq,
        num_states,
        &start_prob,
        &trans_prob,
        &emit_prob,
    );

    // --- Print Results ---
    println!("🔍 Viterbi Algorithm Example");
    println!("---------------------------");
    
    let observed_str: Vec<&str> = observations_seq
        .iter()
        .map(|&idx| observations_map[idx])
        .collect();
    println!("Observations: {:?}", observed_str);

    let path_str: Vec<&str> = path_indices
        .iter()
        .map(|&idx| states[idx])
        .collect();
    println!("Most Likely Path: {:?}", path_str);
    
    println!("Log Probability:  {:.6}", log_prob);
    println!("Actual Probability: {:.2e}", log_prob.exp());
    
    // --- Manual Calculation Check ---
    // Path: Sunny -> Sunny -> Rainy
    // P(Sunny_start) * P(Walk|Sunny) = 0.6 * 0.6 = 0.36
    // P(Sunny|Sunny) * P(Shop|Sunny) = 0.7 * 0.3 = 0.21
    // P(Rainy|Sunny) * P(Clean|Rainy) = 0.3 * 0.5 = 0.15
    // Prob(Sunny, Sunny, Rainy) = 0.36 * 0.21 * 0.15 = 0.01134
    // log(0.01134) = -4.479
    //
    // Path: Sunny -> Rainy -> Rainy
    // P(Sunny_start) * P(Walk|Sunny) = 0.6 * 0.6 = 0.36
    // P(Rainy|Sunny) * P(Shop|Rainy) = 0.3 * 0.4 = 0.12
    // P(Rainy|Rainy) * P(Clean|Rainy) = 0.6 * 0.5 = 0.30
    // Prob(Sunny, Rainy, Rainy) = 0.36 * 0.12 * 0.30 = 0.01296
    // log(0.01296) = -4.346
    //
    // The implementation result (-4.346) matches the manual check for the most likely path.
}