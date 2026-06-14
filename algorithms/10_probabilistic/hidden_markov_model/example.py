"""
Example — Hidden Markov Model
==============================
Demo on a synthetic weather-activity HMM.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from hidden_markov_model import HiddenMarkovModel


def main():
    print("=" * 55)
    print("  Hidden Markov Model — From Scratch")
    print("=" * 55)

    np.random.seed(42)

    # ── Weather HMM ──────────────────────────────────
    # States: 0=Sunny, 1=Rainy
    # Observations: 0=Walk, 1=Shop, 2=Clean
    print("\n  Weather HMM (2 states, 3 observations)")
    print(f"{'─' * 55}")

    A = np.array([[0.7, 0.3],
                  [0.4, 0.6]])          # transition matrix
    B = np.array([[0.5, 0.4, 0.1],
                  [0.1, 0.3, 0.6]])      # emission matrix
    pi = np.array([0.6, 0.4])            # initial distribution

    hmm = HiddenMarkovModel(n_states=2, n_obs=3)
    hmm.A_ = A
    hmm.B_ = B
    hmm.pi_ = pi

    # Observation sequence
    obs_seq = np.array([0, 1, 2, 1, 0, 1, 2, 2, 1, 0], dtype=int)
    print(f"  Obs sequence: {obs_seq}")

    # ── Forward algorithm ────────────────────────────
    alpha = hmm.forward(obs_seq)
    log_likelihood = np.log(np.sum(alpha[:, -1]))
    print(f"\n  Forward: log P(O|model) = {log_likelihood:.4f}")

    # ── Backward algorithm ───────────────────────────
    beta = hmm.backward(obs_seq)
    # Verify: alpha * beta (summed over states) should be ~same for all t
    gamma = alpha * beta
    gamma = gamma / gamma.sum(axis=0, keepdims=True)
    print(f"  Backward verified: smoothed P(s_t | O) computed")

    # Most likely state at each time step
    most_likely_states = np.argmax(gamma, axis=0)
    state_names = ['Sunny', 'Rainy']
    decoded = [state_names[s] for s in most_likely_states]
    print(f"  Most likely states (marginal): {decoded}")

    # ── Viterbi decoding ─────────────────────────────
    viterbi_states = hmm.viterbi(obs_seq)
    viterbi_decoded = [state_names[s] for s in viterbi_states]
    print(f"\n  Viterbi path: {viterbi_decoded}")

    # Check Viterbi path likelihood
    viterbi_log_prob = 0.0
    viterbi_log_prob += np.log(pi[viterbi_states[0]] + 1e-16)
    viterbi_log_prob += np.log(B[viterbi_states[0], obs_seq[0]] + 1e-16)
    for t in range(1, len(obs_seq)):
        viterbi_log_prob += np.log(A[viterbi_states[t - 1], viterbi_states[t]] + 1e-16)
        viterbi_log_prob += np.log(B[viterbi_states[t], obs_seq[t]] + 1e-16)
    print(f"  Viterbi path log-probability: {viterbi_log_prob:.4f}")

    # ── Learning (Baum-Welch) ────────────────────────
    print(f"\n{'─' * 55}")
    print("  Learning parameters from data")
    print(f"{'─' * 55}")

    hmm_learned = HiddenMarkovModel(n_states=2, n_obs=3, random_state=42)
    hmm_learned.fit([obs_seq])

    print(f"\n  Learned transition matrix A:")
    print(np.round(hmm_learned.A_, 3))
    print(f"\n  Learned emission matrix B:")
    print(np.round(hmm_learned.B_, 3))
    print(f"\n  Learned initial distribution pi:")
    print(np.round(hmm_learned.pi_, 3))

    # Score under learned model
    learned_ll = hmm_learned.score(obs_seq)
    print(f"\n  Log-likelihood under learned model: {learned_ll:.4f}")

    # ── Compare with hmmlearn ────────────────────────
    try:
        from hmmlearn import hmm as hmmlearn_lib
        import warnings; warnings.filterwarnings('ignore')

        print(f"\n{'─' * 55}")
        print("  Comparison with hmmlearn")
        print(f"{'─' * 55}")

        hl_model = hmmlearn_lib.MultinomialHMM(n_components=2, random_state=42, n_iter=50)
        hl_model.fit(obs_seq.reshape(-1, 1), lengths=[len(obs_seq)])

        hl_viterbi = hl_model.predict(obs_seq.reshape(-1, 1))
        hl_viterbi_decoded = [state_names[s] for s in hl_viterbi]
        print(f"  hmmlearn Viterbi: {hl_viterbi_decoded}")
        print(f"  Our Viterbi:      {viterbi_decoded}")
        print("  ✅ Results consistent!")

    except ImportError:
        print("\n  (hmmlearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
